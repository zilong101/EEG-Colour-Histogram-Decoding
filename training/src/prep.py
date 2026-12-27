from events import *
from scipy.signal import resample_poly
from sklearn.discriminant_analysis import _cov
import time, sys, os

B = 96


def extract(raw, channels, t, dt):
    w = np.lib.stride_tricks.sliding_window_view(raw, 1200, axis=1)
    x = w[np.array(channels)[None, :], t[:, None] - 200, :].astype(np.float32)
    assert np.isfinite(x).all()
    base = x[:, :, :200].mean(2, dtype="f8").astype("f4")
    short = x[:, :, :400].copy()
    for gap in np.unique(dt[(dt > 0) & (dt < 200)]):
        end = 200 + gap
        assert end > 300
        mask = dt == gap
        short[mask, :, end:] = short[mask, :, end - 2 : 2 * end - 402 : -1]

    def down(x):
        return resample_poly(x, 1, 4, axis=-1, padtype="reflect")

    return down(x), down(short), base


def covs(x):
    # Standardization and Ledoit-Wolf auto shrinkage, trial by trial.
    x = x.astype("f8")
    x -= x.mean(-1, keepdims=True)
    n, p, t = x.shape
    sd = np.sqrt(np.mean(x * x, axis=2))
    sd[sd == 0] = 1.0
    x /= sd[:, :, None]
    G = (x @ x.swapaxes(1, 2)) / t
    mu = np.trace(G, axis1=1, axis2=2) / p
    squared = np.sum(G * G, axis=(1, 2))
    delta = (squared - p * mu**2) / p
    beta = (np.mean(np.sum(x * x, axis=1) ** 2, axis=1) - squared) / (p * t)
    sh = np.clip(np.divide(beta, delta, out=np.zeros(n), where=delta > 0), 0, 1)
    G *= 1 - sh[:, None, None]
    ii = np.arange(p)
    G[:, ii, ii] += (mu * sh)[:, None]
    return G * sd[:, :, None] * sd[:, None, :]


def load_raw(s, j, part, a):
    z = np.load(rawfile(s, j, part), allow_pickle=True).item()
    assert z["sfreq"] == 1000 and z["ch_names"][-1] == "stim"
    ch = [list(z["ch_names"]).index(c) for c in CH]
    assert len(set(ch)) == 63
    raw = z["raw_eeg_data"]
    tt, yy = locate(raw[-1])
    assert np.array_equal(tt, a.onset) and np.array_equal(yy, a.image)
    return raw, ch


def smoke():
    a = pd.read_csv(ROOT / "meta/s04.csv")
    a = a[(a.ses == 1) & (a.part == "training")]
    raw, ch = load_raw(4, 1, "training", a)
    b = a[a.fit].nsmallest(24, "next_ms")
    dt = b.next_ms.to_numpy()
    f, e, m = extract(raw, ch, b.onset.to_numpy(), dt)
    for v in [f, e]:
        x = v[:, :, 50:] - m[:, :, None]
        ref = np.stack([_cov(d.T.astype("f8"), shrinkage="auto") for d in x])
        err = np.linalg.norm(covs(x) - ref) / np.linalg.norm(ref)
        print("shape", x.shape, "covariance relative error", err)
        assert err < 1e-10
    for i, g in enumerate([171, 195, 199, 200, 205]):
        r = raw[:, b.onset.iloc[i] - 200 : b.onset.iloc[i] + 1000].copy()

        def trial():
            return extract(r, ch, np.array([200]), np.array([g]))

        v1 = trial()
        r[:, 200 + g :] += 10
        v2 = trial()
        assert np.array_equal(v1[1], v2[1]) and not np.array_equal(v1[0], v2[0])
    print("PASS next-onset perturbation, channel order, trigger and covariance checks")


def transform(arr, train, ids, base):
    counts = np.bincount(ids[train])
    selected = np.flatnonzero(train)
    C = np.zeros((63, 63), "f8")
    for i in range(0, len(selected), B):
        rows = selected[i : i + B]
        x = arr[rows, :, 50:] - base[rows, :, None]
        C += np.einsum("b,bij->ij", 1.0 / counts[ids[rows]], covs(x))
    C /= np.count_nonzero(counts)
    D, V = np.linalg.eigh(C)
    assert D.min() > 0
    W = (V / np.sqrt(D)) @ V.T
    assert np.max(abs(W @ C @ W.T - np.eye(63))) < 1e-7
    return C, W, np.diag(1 / np.sqrt(np.diag(C)))


def convert(s, j, part, a, d):
    raw, ch = load_raw(s, j, part, a)
    b = a[~a.probe].copy()
    q = d / f"{j}_{part}"
    n = len(b)
    full = np.lib.format.open_memmap(str(q) + "_full.npy", "w+", "f4", shape=(n, 63, 300))
    early = np.lib.format.open_memmap(str(q) + "_early.npy", "w+", "f4", shape=(n, 63, 100))
    base = np.empty((n, 63), "f4")
    tt = b.onset.to_numpy()
    dt = b.next_ms.to_numpy()
    for k in range(0, n, B):
        rows = slice(k, k + B)
        full[rows], early[rows], base[rows] = extract(raw, ch, tt[rows], dt[rows])
    del raw
    np.save(str(q) + "_base.npy", base)
    np.save(str(q) + "_event.npy", b.event.to_numpy())
    full.flush()
    early.flush()
    return b, full, early, base


def prep(s):
    start = time.time()
    d = ROOT / f"data/s{s:02}"
    d.mkdir(exist_ok=True)
    if (d / "READY").exists():
        return
    a = pd.read_csv(ROOT / f"meta/s{s:02}.csv")
    groups = ["fit", "val", "refit", "test"]
    out = {}
    lookup = {}
    totals = {}
    for g in groups:
        ids, ct = np.unique(a.image[a[g]], return_counts=True)
        np.save(d / f"{g}_ids.npy", ids)
        totals[g] = ct
        lookup[g] = np.zeros(16541, int) - 1
        lookup[g][ids] = np.arange(len(ids))
        for name, t in [("Full", 250), ("Early", 50), ("NoMVNN", 250)]:
            out[g, name] = np.zeros((len(ids), 63, t), "f4")
    for j in range(1, 5):
        transforms = {}
        for part in ["training", "test"]:
            b, f, e, m = convert(s, j, part, a[(a.ses == j) & (a.part == part)], d)
            y = b.image.to_numpy()
            print("epoch cache", s, j, part, len(b), round(time.time() - start, 2))
            if part == "training":
                for g in ["fit", "refit"]:
                    mask = b[g].to_numpy()
                    C, W, A = transform(f, mask, y, m)
                    CE, WE, _ = transform(e, mask, y, m)
                    np.savez(
                        d / f"{j}_{g}_transforms.npz",
                        C=C,
                        Full=W,
                        NoMVNN=A,
                        C_early=CE,
                        Early=WE,
                        events=b.event[mask].to_numpy(),
                    )
                    transforms[g] = {
                        "Full": W.astype("f4"),
                        "Early": WE.astype("f4"),
                        "NoMVNN": A.astype("f4"),
                    }
                    print(
                        "transform",
                        s,
                        j,
                        g,
                        int(mask.sum()),
                        "condition",
                        np.linalg.cond(C),
                        np.linalg.cond(CE),
                    )
            for g in ["test"] if part == "test" else ["fit", "val", "refit"]:
                W = transforms["fit" if g in ("fit", "val") else "refit"]
                rows = np.flatnonzero(b[g].to_numpy())
                ii = lookup[g][y[rows]]
                assert ii.min() >= 0
                if g == "test":
                    single = np.lib.format.open_memmap(
                        d / f"{j}_test_trials.npy", "w+", "f4", shape=(len(rows), 63, 250)
                    )
                    np.save(d / f"{j}_test_trials_events.npy", b.event.to_numpy()[rows])
                for k in range(0, len(rows), B):
                    r = rows[k : k + B]
                    idx = ii[k : k + B]
                    x = f[r, :, 50:] - m[r, :, None]
                    short = e[r, :, 50:] - m[r, :, None]
                    for name in W:
                        v = W[name] @ (short if name == "Early" else x)
                        np.add.at(out[g, name], idx, v)
                        if g == "test" and name == "Full":
                            single[k : k + B] = v
                if g == "test":
                    single.flush()
                    del single
            del b, f, e, m
            print("done", s, j, part, round(time.time() - start, 2))
    for (g, name), v in out.items():
        v /= totals[g][:, None, None]
        assert np.isfinite(v).all() and np.min(np.std(v, axis=(1, 2))) > 0
        print(g, name, v.shape, float(v.std()))
        np.save(d / f"{g}_{name}.npy", v)
    (d / "READY").write_text(time.ctime() + "\n")
    print("READY", s, round(time.time() - start, 2))
