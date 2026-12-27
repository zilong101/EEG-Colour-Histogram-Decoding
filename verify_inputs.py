"""Optional checks of locally supplied neural outputs or regional test histograms."""

import argparse
from pathlib import Path
import numpy as np
from core import DATA, LABELS, neighbours, rank_data


def verify_scores(root):
    with np.load(DATA / "ranking.npz", allow_pickle=False) as a:
        names, seeds = a["conditions"], a["seeds"]
        caps, comparisons, ties = a["better_capped"], a["full_pairs"], a["target_ties"]
    for i, name in enumerate(names):
        condition = LABELS.get(name, name)
        for s in range(10):
            for j, seed in enumerate(seeds):
                path = root / condition / f"s{s+1:02}" / f"sim_{seed}.npy"
                cap, pair = rank_data(np.load(path, allow_pickle=False))
                np.testing.assert_array_equal(cap, caps[i, s, j], err_msg=str(path))
                np.testing.assert_array_equal((pair == 0).sum(-1), ties[i, s, j], err_msg=str(path))
                if condition == "Full":
                    np.testing.assert_array_equal(pair, comparisons[s, j], err_msg=str(path))
    print("PASS compact rankings against all 360 supplied similarity matrices")


def verify_neighbours(path):
    h = np.load(path, allow_pickle=False)
    assert h.shape == (200, 512) and np.isfinite(h).all()
    for (_, expected), v in zip(neighbours(), (h[:, :256], h[:, 256:])):
        x = v.astype("f8")
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        d = 1 - x @ x.T
        np.fill_diagonal(d, np.inf)
        np.testing.assert_array_equal(np.argsort(d, axis=1, kind="stable")[:, :10], expected)
    print("PASS all 4,000 neighbour assignments from test histograms")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path)
    p.add_argument("--histograms", type=Path)
    args = p.parse_args()
    if not (args.scores or args.histograms):
        p.error("Supply at least one optional input")
    if args.scores:
        verify_scores(args.scores)
    if args.histograms:
        verify_neighbours(args.histograms)
