"""Group-level RSA inference for the two main temporal families in Tables S6b and S6d."""

from collections import defaultdict
import numpy as np
from core import DATA, REF, SIGNS, read, write

# Student t quantiles at .95 and .975 with nine degrees of freedom.
CRITICAL = (1.8331129326536335, 2.2621571628540993)


def series(beta, two_sided):
    """Synchronise all 1,024 participant sign vectors across time and contrasts."""
    assert beta.shape == (10, 97)
    sums = SIGNS @ beta
    t = 3 * sums / np.sqrt(10 * (beta * beta).sum(axis=0) - sums**2)
    assert np.isfinite(t).all()
    threshold = CRITICAL[int(two_sided)]
    maxima = np.zeros(len(SIGNS))
    observed = []
    for direction in (1, -1) if two_sided else (1,):
        v = direction * t
        running = np.zeros(len(SIGNS))
        for scores in v.T:
            running = np.where(scores > threshold, running + scores, 0)
            maxima = np.maximum(maxima, running)
        # The last row of SIGNS contains only +1.
        edges = np.diff(np.r_[0, (v[-1] > threshold).astype(int), 0])
        for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            observed.append((direction, 20 + i * 10, 20 + (j - 1) * 10, v[-1, i:j].sum()))
    return observed, maxima


def curves(tag):
    by_model = defaultdict(list)
    for r in read(DATA / f"rsa_{tag}.csv"):
        name = r["dataset" if tag == "masks" else "model"]
        if name != "Base":
            by_model[name].append(r)  # Base replicates SAM_all, outside the 22 curves.
    for name, rows in by_model.items():
        rows.sort(key=lambda r: (int(r["sub"]), int(r["ms"])))
        assert [(int(r["sub"]), int(r["ms"])) for r in rows] == [
            (s, t) for s in range(1, 11) for t in range(20, 981, 10)
        ]
        labels = (
            ["Lobj", "Lsur", "abObj", "abSur"] if name == "Marginal" else ["Object", "Surround"]
        )
        data = {}
        for key in labels:
            col = key.lower() if tag == "masks" else key
            data[key] = np.array([float(r[col]) for r in rows]).reshape(10, -1)
        if name != "Marginal":
            data["Object-Surround"] = data["Object"] - data["Surround"]
        for label, x in data.items():
            yield name, label, x


def clusters(out):
    for tag, n in [("masks", 33), ("controls", 22)]:
        null = np.zeros(len(SIGNS))
        records = []
        count = 0
        for name, key, values in curves(tag):
            obs, series_null = series(values, key == "Object-Surround")
            null = np.maximum(null, series_null)
            records.extend((name, key, *row) for row in obs)
            count += 1
        assert count == n
        expected = {}
        for r in read(REF / f"rsa_{tag}.csv"):
            if r.get("model") == "Base":
                continue
            model = r.get("dataset", r.get("model"))
            idx = (model, r["contrast"], int(r["sign"]), int(r["first_ms"]), int(r["last_ms"]))
            expected[idx] = (
                float(r["mass"]),
                float(r["p_global_max" if tag == "masks" else "p_all22"]),
            )
        table = [["model", "contrast", "sign", "first_ms", "last_ms", "mass", "p_corrected"]]
        for *identity, mass in records:
            p = (null >= mass - 1e-9).mean()
            np.testing.assert_allclose(
                (mass, p), expected.pop(tuple(identity)), rtol=1e-10, atol=1e-10
            )
            table.append([*identity, mass, p])
        assert not expected
        write(out / f"rsa_{tag}.csv", table)
        focus = "SAM_all" if tag == "masks" else "Joint"
        strongest = min(line[-1] for line in table[1:] if line[:2] == [focus, "Object-Surround"])
        print(
            f"PASS RSA {tag}: {count} curves, {len(records)} clusters. {focus} Object-Surround minimum adjusted p = {strongest:.6f}"
        )
