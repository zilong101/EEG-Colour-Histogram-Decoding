"""Lossless for fractional top-1/top-5 and Full pairwise comparisons, not for arbitrary scores."""

from pathlib import Path
import csv
import itertools
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REF = ROOT / "reference"
TR = ROOT / "training" / "reference"
SEED = 20261222
LABELS = {"L* only": "Lonly", "a*b* only": "abOnly", "CLIP-A": "CLIPA", "CLIP-B": "CLIPB"}
SIGNS = np.array(list(itertools.product((-1, 1), repeat=10)))
BOOTS = np.random.default_rng(SEED).integers(10, size=(50000, 10))


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with file.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerows(rows)


def compare(file, rows, keys):
    """Validate each reported value only after the corresponding estimates are ready."""
    with file.open(encoding="utf-8-sig", newline="") as stream:
        header, *expected = csv.reader(stream)
    if header != rows[0]:
        raise ValueError(f"{file.name}: field mismatch {header} vs {rows[0]}")

    def index(values):
        out = {tuple(str(x) for x in row[:keys]): row[keys:] for row in values}
        if len(out) != len(values):
            raise ValueError(f"Non-unique keys in {file}")
        return out

    exp, got = index(expected), index(rows[1:])
    assert exp.keys() == got.keys(), (file.name, exp.keys() ^ got.keys())
    for key, row in exp.items():
        if file.name in ("table1.csv", "table2.csv"):
            assert list(map(str, got[key])) == row, (file.name, key, row, got[key])
        else:
            np.testing.assert_allclose(
                np.array(got[key], float),
                np.array(row, float),
                rtol=1e-9,
                atol=1e-10,
                err_msg=f"{file.name} {key}",
            )


def adjust(values, holm=False):
    p = np.asarray(values, float)
    order = np.argsort(p)
    m = len(order)
    q = np.empty_like(p)
    if holm:
        q[order] = np.maximum.accumulate(p[order] * np.arange(m, 0, -1))
    else:
        scaled = p[order] * m / np.arange(1, m + 1)
        q[order] = np.minimum.accumulate(scaled[::-1])[::-1]
    return q.clip(0, 1)


def paired(delta):
    """Estimate, participant bootstrap, direction count, paired d_z, exact two-sided p."""
    assert delta.shape == (10,)
    p = (np.abs(SIGNS @ delta) >= abs(delta.sum()) - 1e-9).mean()
    lo, hi = np.quantile(delta[BOOTS].mean(1), [0.025, 0.975])
    return [delta.mean(), lo, hi, int((delta > 1e-7).sum()), delta.mean() / delta.std(ddof=1), p]


def rank_data(sim):
    # A tie crossing a cut-off receives a fractional share of the remaining places.
    assert sim.shape == (200, 200) and np.isfinite(sim).all()
    top = np.sort(sim, axis=1)[:, -5:]
    capped = (sim[..., None] < top[:, None, :]).sum(-1).astype("u1")
    comparison = np.sign(sim.diagonal()[:, None] - sim).astype("i1")
    return capped, comparison


def credit(capped, k):
    """Assign k places per row to candidates with the smallest numbers of higher scores."""
    cut = np.partition(capped, k - 1, axis=-1)[..., k - 1, None]
    assert k in (1, 5) and (cut < k).all()
    tied = capped == cut
    scores = (capped < cut) + tied * ((k - cut) / tied.sum(-1, keepdims=True))
    np.testing.assert_allclose(scores.sum(-1), k, atol=1e-10)
    return scores


def participant(rows, key, **conditions):
    kept = [r for r in rows if all(r[name] == value for name, value in conditions.items())]
    kept.sort(key=lambda row: int(row["sub"]))
    assert [int(d["sub"]) for d in kept] == list(range(1, 11))
    return np.array([float(d[key]) for d in kept])


def neighbours():
    rows = read(DATA / "neighbours.csv")
    assert len(rows) == 400
    for region in ("object", "surround"):
        part = [r for r in rows if r["region"] == region]
        assert [int(r["query_id"]) for r in part] == list(range(1, 201))
        ix = np.array([[int(row[f"neighbour_{i}"]) - 1 for i in range(1, 11)] for row in part])
        assert (ix >= 0).all() and (ix < 200).all()
        assert (ix != np.arange(200)[:, None]).all() and (np.diff(np.sort(ix), axis=1) > 0).all()
        yield region, ix
