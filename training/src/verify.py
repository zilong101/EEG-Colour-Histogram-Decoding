from events import *
from sklearn.discriminant_analysis import _cov
import sys, time


def verify(s, partial=False):
    d = ROOT / f"data/s{s:02}"
    A = pd.read_csv(ROOT / f"meta/s{s:02}.csv")
    selected = {}
    for g in ["fit", "refit", "test", "val"]:
        ids = np.load(d / f"{g}_ids.npy")
        assert np.array_equal(ids, np.unique(A.image[A[g]]))
        selected[g] = ids[np.linspace(0, len(ids) - 1, 7).astype(int)]
    combined = {}
    for j in range(1, 2 if partial else 5):
        wdev = np.load(d / f"{j}_fit_transforms.npz")
        wfinal = np.load(d / f"{j}_refit_transforms.npz")
        for part in ("training", "test"):
            a = A[(A.ses == j) & (A.part == part) & ~A.probe].reset_index(drop=True)
            prefix = d / f"{j}_{part}"
            assert np.array_equal(np.load(str(prefix) + "_event.npy"), a.event)
            X = np.load(str(prefix) + "_full.npy", "r")
            E = np.load(str(prefix) + "_early.npy", "r")
            M = np.load(str(prefix) + "_base.npy", "r")
            for g in ["fit", "val", "refit"] if part == "training" else ["test"]:
                W = wdev if g in ["fit", "val"] else wfinal
                if g in ["fit", "refit"]:
                    assert np.array_equal(W["events"], a.event[a[g]])
                    assert np.allclose(W["Full"] @ W["C"] @ W["Full"].T, np.eye(63), atol=1e-7)
                    assert np.allclose(
                        W["Early"] @ W["C_early"] @ W["Early"].T, np.eye(63), atol=1e-7
                    )
                    assert np.array_equal(W["NoMVNN"], np.diag(1 / np.sqrt(np.diag(W["C"]))))
                if g == "test":
                    by_trial = np.load(d / f"{j}_test_trials.npy", "r")
                    assert np.array_equal(
                        a.event[a.test], np.load(d / f"{j}_test_trials_events.npy")
                    )
                for img in selected[g]:
                    idx = np.flatnonzero(a[g] & (a.image == img))
                    if len(idx) == 0:
                        continue
                    for name in ("Full", "Early", "NoMVNN"):
                        raw = (E if name == "Early" else X)[idx, :, 50:].astype("f8") - M[
                            idx, :, None
                        ]
                        proj = raw.mean(0).T @ W[name].T
                        combined.setdefault((g, name, img), []).append((proj.T, len(idx)))
                        if g == "test" and name == "Full":
                            trial = by_trial[(a.image[a.test] == img).to_numpy()].mean(0)
                            np.testing.assert_allclose(proj.T, trial, atol=1e-4, rtol=1e-4)
    if partial:
        return
    maxerr = 0.0
    for g, imgs in selected.items():
        for name in ("Full", "Early", "NoMVNN"):
            X = np.load(d / f"{g}_{name}.npy", "r")
            ids = np.load(d / f"{g}_ids.npy")
            for img in imgs:
                means, weights = zip(*combined[g, name, img])
                expected = np.average(means, axis=0, weights=weights)
                actual = X[np.searchsorted(ids, img)]
                err = np.linalg.norm(expected - actual) / np.linalg.norm(expected)
                maxerr = max(maxerr, float(err))
                assert err < 1.0e-4, (s, g, name, img, err)
    print("PASS", s, "84 average reconstructions, max relative error", maxerr)
    (d / "VERIFIED").write_text(json.dumps(dict(sub=s, time=time.ctime(), max_error=maxerr)) + "\n")
