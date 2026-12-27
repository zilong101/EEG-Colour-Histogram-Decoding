"""Optional checks of locally supplied neural outputs or regional test histograms."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from core import DATA, LABELS, REF, TR, credit, neighbours, rank_data, read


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
                np.testing.assert_array_equal(
                    (pair == 0).sum(-1), ties[i, s, j], err_msg=str(path)
                )
                if condition == "Full":
                    np.testing.assert_array_equal(pair, comparisons[s, j], err_msg=str(path))
    print("PASS compact rankings against all 360 supplied similarity matrices")


def verify_full_run(folder):
    """Check a single completed Full run against independent, frozen summaries."""

    def record(name):
        return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))

    done = record("done")
    participant = done["sub"]
    assert done["condition"] == "Full" and 1 <= participant <= 10
    cfg = json.loads((TR.parent / "settings.json").read_text(encoding="utf-8"))
    seeds = cfg["seeds"]
    assert [r["seed"] for r in done["per_seed"]] == seeds
    index = participant - 1
    with np.load(DATA / "ranking.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(a["seeds"], seeds)
        full = a["conditions"].tolist().index("Full")
        caps = a["better_capped"][full, index]
        pairs = a["full_pairs"][index]
        ties = a["target_ties"][full, index]

    def history(stage, seed):
        saved = record(f"{stage}_{seed}")
        assert (saved["sub"], saved["condition"], saved["stage"], saved["seed"]) == (
            participant,
            "Full",
            stage,
            seed,
        )
        rows = saved["history"]
        assert [x["epoch"] for x in rows] == list(range(1, len(rows) + 1))
        assert np.isfinite([x["train"] for x in rows]).all()
        if stage == "refit":
            assert len(rows) == saved["selected_epoch"] == budget
            return
        vals = [x["val"] for x in rows]
        assert np.isfinite(vals).all()
        best = int(np.argmin(vals)) + 1
        assert best == saved["selected_epoch"]
        assert len(rows) == min(best + cfg["patience"], cfg["max_epochs"])
        return best

    choices = [history("dev", seed) for seed in seeds]
    budget = int(np.median(choices))
    assert record("budget") == dict(seeds=seeds, best=choices, median=budget)
    assert done["budget"] == budget
    print(f"Full s{participant:02}, selected epochs {choices}, refit {budget}")
    (epoch_row,) = [
        r
        for r in read(TR / "selected_epochs.csv")
        if int(r["participant"]) == participant and r["condition"] == "Full"
    ]
    assert choices == [int(epoch_row[f"selected_{seed}"]) for seed in seeds]
    assert budget == int(epoch_row["refit_epochs"])
    metrics = {
        int(r["seed"]): r
        for r in read(DATA / "seeds.csv")
        if int(r["participant"]) == participant and r["model"] == "Full"
    }
    hashes = {
        int(r["seed"]): r["sha256_float32_le_c_order"]
        for r in read(REF / "full_score_hashes.csv")
        if int(r["participant"]) == participant
    }
    scores = []
    for j, seed in enumerate(seeds):
        history("refit", seed)
        sim = np.load(folder / f"sim_{seed}.npy", allow_pickle=False)
        cap, pair = rank_data(sim)
        achieved = [float(credit(cap, k).diagonal().mean()) for k in (1, 5)]
        scores.append(achieved)
        raw = sim.astype("<f4", copy=False).tobytes(order="C")
        same = (
            sim.dtype.kind == "f"
            and sim.itemsize == 4
            and hashlib.sha256(raw).hexdigest() == hashes[seed]
        )
        print(
            f"Seed {seed}: top-1 {achieved[0]:.4%}, top-5 {achieved[1]:.4%}, exact scores {same}"
        )
        row = done["per_seed"][j]
        expected = metrics[seed]
        assert int(expected["refit_epochs"]) == budget
        for source in (row, expected):
            np.testing.assert_allclose(
                achieved, [float(source[k]) for k in ("top1", "top5")], rtol=0, atol=1e-12
            )
        ntied = (pair == 0).sum(-1)
        assert int((ntied > 1).sum()) == row["tied_queries"] == int(expected["queries_with_ties"])
        np.testing.assert_array_equal(ntied, ties[j])
        np.testing.assert_array_equal(cap, caps[j])
        np.testing.assert_array_equal(pair, pairs[j])
        assert same, f"Ranks agree but raw float32 scores differ for seed {seed}"
    first, five = np.mean(scores, axis=0)
    print(f"PASS Full s{participant:02}, three refits, mean top-1 {first:.4%}, top-5 {five:.4%}")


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
    p.add_argument(
        "--full-run",
        type=Path,
        metavar="DIR",
        help="Strictly check one Full run, e.g. work/results/Full/s01",
    )
    args = p.parse_args()
    if not (args.scores or args.histograms or args.full_run):
        p.error("Supply at least one optional input")
    if args.scores:
        verify_scores(args.scores)
    if args.histograms:
        verify_neighbours(args.histograms)
    if args.full_run:
        verify_full_run(args.full_run)
