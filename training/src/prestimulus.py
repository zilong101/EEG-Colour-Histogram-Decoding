"""Strict pre-onset control: extract before any filtering or other time operations."""

from events import ROOT, CH, VAL
from prep import load_raw, covs
from scipy.signal import resample_poly
from sklearn.discriminant_analysis import _cov
import pandas as pd, numpy as np, sys, time, json

B = 160


def batches(rows):
    for i in range(0, len(rows), B):
        yield rows[i : i + B]


def samples(raw, ch, t):
    assert t.min() >= 200 and t.max() <= raw.shape[1]
    x = np.lib.stride_tricks.sliding_window_view(raw, 200, axis=1)[
        np.array(ch)[None, :], t[:, None] - 200, :
    ].astype("f4")
    x -= x.mean(-1, keepdims=True, dtype="f8").astype("f4")
    out = resample_poly(x, 1, 4, axis=-1, padtype="reflect")
    assert out.shape == (len(t), 63, 50) and np.isfinite(out).all()
    return out


def whitener(x, ids, idx):
    C = np.zeros((63, 63), "f8")
    counts = np.bincount(ids[idx])
    for r in batches(idx):
        C += np.einsum("b,bij->ij", 1 / counts[ids[r]], covs(x[r]))
    C /= np.count_nonzero(counts)
    d, v = np.linalg.eigh(C)
    assert d.min() > 0
    W = (v / np.sqrt(d)) @ v.T
    np.testing.assert_allclose(W @ C @ W.T, np.eye(63), atol=1e-7)
    return C, W


def smoke():
    a = pd.read_csv(ROOT / "meta/s01.csv")
    b = a[(a.ses == 1) & (a.part == "test")]
    raw, ch = load_raw(1, 1, "test", b)
    ts = b[b.test].onset.to_numpy()[:20]
    xs = samples(raw, ch, ts)
    for t, x in zip(ts, xs):
        block = raw[:, t - 200 : t + 500].copy()
        block[:, 200:] = np.nan
        y = samples(block, ch, np.array([200]))[0]
        assert np.array_equal(x, y)
        ref = raw[ch, t - 200 : t].astype("f4")
        ref -= ref.mean(1, keepdims=True, dtype="f8").astype("f4")
        np.testing.assert_array_equal(y, resample_poly(ref, 1, 4, axis=-1, padtype="reflect"))
    cov = covs(xs)
    ref = np.stack([_cov(x.T.astype("f8"), shrinkage="auto") for x in xs])
    rel = np.linalg.norm(cov - ref) / np.linalg.norm(ref)
    assert rel < 1e-10
    print("PASS raw half-open interval, post-onset NaN invariance, reference covariance", rel)


def run(s):
    start = time.time()
    d = ROOT / f"data/prestim/s{s:02}"
    d.mkdir(exist_ok=True, parents=True)
    if (d / "READY").exists():
        return
    orig = ROOT / f"data/s{s:02}"
    assert (orig / "VERIFIED").exists()
    a = pd.read_csv(ROOT / f"meta/s{s:02}.csv")
    groups = ["fit", "val", "refit", "test"]
    lookup = {}
    totals = {}
    out = {}
    check = {}
    for g in groups:
        ids, ct = np.unique(a.image[a[g]], return_counts=True)
        assert np.array_equal(ids, np.load(orig / f"{g}_ids.npy"))
        if g == "fit":
            assert not np.isin((ids - 1) // 10, (VAL - 1) // 10).any()
        if g == "val":
            assert np.array_equal(ids, np.sort(VAL))
        lookup[g] = np.full(16541, -1, int)
        lookup[g][ids] = np.arange(len(ids))
        totals[g] = ct
        out[g] = np.zeros((len(ids), 63, 50), "f4")
        check[g] = {i: [] for i in np.linspace(0, len(ids) - 1, 9, dtype=int)}
    for j in range(1, 5):
        W = {}
        for part in ["training", "test"]:
            b = a[(a.ses == j) & (a.part == part)]
            raw, ch = load_raw(s, j, part, b)
            b = b[~b.probe]
            ids = b.image.to_numpy()
            ts = b.onset.to_numpy()
            x = np.empty((len(ts), 63, 50), "f4")
            for r in batches(np.arange(len(ts))):
                x[r] = samples(raw, ch, ts[r])
            del raw
            if part == "training":
                for g in ["fit", "refit"]:
                    idx = np.flatnonzero(b[g].to_numpy())
                    rows = b.event.to_numpy()[idx]
                    assert np.array_equal(rows, np.load(orig / f"{j}_{g}_transforms.npz")["events"])
                    C, W[g] = whitener(x, ids, idx)
                    np.savez(d / f"{j}_{g}.npz", events=rows, C=C, W=W[g])
            for g in ["fit", "val", "refit"] if part == "training" else ["test"]:
                wt = W["fit" if g in ["fit", "val"] else "refit"]
                rows = np.flatnonzero(b[g].to_numpy())
                pick = lookup[g][ids[rows]]
                assert pick.min() >= 0
                for ix in batches(np.arange(len(rows))):
                    y = wt.astype("f4") @ x[rows[ix]]
                    np.add.at(out[g], pick[ix], y)
                for u, v in check[g].items():
                    for row in rows[pick == u]:
                        v.append(wt @ x[row].astype("f8"))
            print(s, j, part, len(ts), round(time.time() - start, 2))
            del x
    errors = []
    for g, values in out.items():
        values /= totals[g][:, None, None]
        assert np.isfinite(values).all() and np.std(values, axis=(1, 2)).min() > 0
        for i, vs in check[g].items():
            assert len(vs) == totals[g][i]
            r = np.mean(vs, axis=0)
            errors.append(np.linalg.norm(r - values[i]) / np.linalg.norm(r))
        np.save(d / f"{g}.npy", values)
    assert max(errors) < 1e-4
    summary = dict(
        sub=s, max_rel_error=float(max(errors)), n_checks=len(errors), seconds=time.time() - start
    )
    (d / "READY").write_text(json.dumps(summary) + "\n")
    print("READY", summary)
