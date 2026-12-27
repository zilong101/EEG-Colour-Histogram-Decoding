"""Verify the primary estimates offline on a CPU. Run with assertions enabled."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import os
import subprocess
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from core import (
    DATA,
    REF,
    ROOT,
    TR,
    SEED,
    LABELS,
    adjust,
    paired,
    credit,
    read,
    write,
    compare,
    neighbours,
    participant,
)


def display(x):
    """Use the manuscript's decimal convention for tables, without altering statistics."""
    return format(
        Decimal(str(round(float(x), 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), ".2f"
    )


def retrieve(out):
    with np.load(DATA / "ranking.npz", allow_pickle=False) as a:
        names = a["conditions"].tolist()
        seeds = a["seeds"].tolist()
        higher = a["better_capped"]
        pairs = a["full_pairs"]
        ties = a["target_ties"]
    cfg = json.loads((ROOT / "training/settings.json").read_text())
    assert len(names) == 12 and names[0] == "Full" and seeds == cfg["seeds"]
    assert {LABELS.get(n, n) for n in names} == set(cfg["conditions"])
    assert higher.shape == (12, 10, 3, 200, 200) and higher.max() == 5
    assert pairs.shape == (10, 3, 200, 200) and (np.abs(pairs) <= 1).all()
    assert (np.diagonal(pairs, axis1=-2, axis2=-1) == 0).all()
    np.testing.assert_array_equal(ties[0], (pairs == 0).sum(-1))
    np.testing.assert_array_equal(
        np.diagonal(higher[0], axis1=-2, axis2=-1), np.minimum(5, (pairs < 0).sum(-1))
    )
    budgets = {
        (r["condition"], int(r["participant"])): int(r["refit_epochs"])
        for r in read(TR / "selected_epochs.csv")
    }
    table = [["Condition", "Top-1 (%)", "Seed SD (pp)", "Top-5 (%)", "Seed SD (pp)"]]
    subjects = [["model", "participant", "top1", "top5", "seed_sd_top1", "seed_sd_top5"]]
    runs = [["model", "participant", "seed", "refit_epochs", "top1", "top5", "queries_with_ties"]]
    null = [["condition", "k", "mean", "null_mean", "q975", "p", "q_BH24"]]
    rng = np.random.default_rng(SEED)
    perms = np.stack([rng.permutation(200) for _ in range(10000)])
    hits = {}
    for index, name in enumerate(names):
        model = LABELS.get(name, name)
        row = [name]
        scores = []
        for k in (1, 5):
            weights = credit(higher[index], k)
            per_query = np.diagonal(weights, axis1=-2, axis2=-1).copy()
            hits[model, k] = per_query.mean(axis=1)
            acc = per_query.mean(axis=2)
            scores.append(acc)
            indiv = acc.mean(1)
            row.extend(
                [
                    f"{display(indiv.mean()*100)} ± {display(indiv.std(ddof=1)*100/np.sqrt(10))}",
                    display(acc.std(1, ddof=1).mean() * 100),
                ]
            )
            # Same relabelling for everyone and every seed. Each row retains 200 candidates.
            mean_credit = weights.mean(axis=(0, 1))
            dist = mean_credit[np.arange(200), perms].mean(1)
            p = (1 + (dist >= indiv.mean() - 1e-12).sum()) / (len(dist) + 1)
            null.append([model, k, indiv.mean(), dist.mean(), np.quantile(dist, 0.975), p])
        table.append(row)
        for j in range(10):
            subjects.append(
                [name, j + 1, *[v[j].mean() for v in scores], *[v[j].std(ddof=1) for v in scores]]
            )
            for b, seed in enumerate(seeds):
                runs.append(
                    [
                        name,
                        j + 1,
                        seed,
                        budgets[model, j + 1],
                        *[v[j, b] for v in scores],
                        int((ties[index, j, b] > 1).sum()),
                    ]
                )
    for row, q in zip(null[1:], adjust([r[-1] for r in null[1:]])):
        row.append(q)
    for f, vals, n in [
        (REF / "table1.csv", table, 1),
        (REF / "chance.csv", null, 2),
        (DATA / "participants.csv", subjects, 2),
        (DATA / "seeds.csv", runs, 3),
    ]:
        compare(f, vals, n)
        write(out / f.name, vals)
    print("PASS Table 1, 120 participant summaries, 360 runs, 24 label tests and BH adjustments")
    print("Top-1 (%)", *(f"{row[0]} {row[1]}" for row in table[1:4]))
    return hits, pairs


def masks(out, hits):
    ratings = read(TR / "ratings.csv")
    flags = [("All images", np.ones(200, bool))]
    flags.extend(
        ("Consensus " + g, np.array([r["original_consensus"] == g for r in ratings]))
        for g in ("Good", "Partial", "Failed")
    )
    flags.extend(
        ("Assessor " + s + " Good", np.array([r[s] == "Good" for r in ratings])) for s in ("A", "B")
    )
    flags.append(("Automatic screen", np.array([r["auto_keep"] == "True" for r in ratings])))
    table = [["Query subset", "n", "Full top-1 (%)", "Full top-5 (%)", "Early top-1 (%)"]]
    for label, keep in flags:
        table.append(
            [
                label,
                int(keep.sum()),
                *[
                    display(100 * hits[c, k][:, keep].mean())
                    for c, k in [("Full", 1), ("Full", 5), ("Early", 1)]
                ],
            ]
        )
    compare(REF / "table2.csv", table, 1)
    write(out / "table2.csv", table)
    print("PASS Table 2, seven query subsets with a fixed 200-candidate pool")
    return flags[1][1]


def fixed(out, pairs, good):
    # A tie receives one half. The target's diagonal half is excluded.
    scores = (pairs.astype("f8") + 1) / 2
    baseline = (scores.sum(-1) - 0.5) / 199
    table = [
        [
            "queries",
            "region",
            "n",
            "all199_percent",
            "nearest10_percent",
            "change_pp",
            "ci_low_pp",
            "ci_high_pp",
            "negative_n",
            "p_two_sided",
            "q_BH4",
        ]
    ]
    detail = [["queries", "region", "participant", "all199", "nearest10", "change_pp"]]
    deltas = {}
    for label, keep in [("all", np.ones(200, bool)), ("Good", good)]:
        control = baseline[:, :, keep].mean((1, 2))
        for region, idx in neighbours():
            nearest = scores[:, :, np.arange(200)[:, None], idx].mean(-1)
            alt = nearest[:, :, keep].mean((1, 2))
            delta = 100 * (alt - control)
            deltas[label + "_" + region + "10"] = delta
            avg, lo, hi, _, _, p = paired(delta)
            table.append(
                [
                    label,
                    region,
                    keep.sum(),
                    control.mean() * 100,
                    alt.mean() * 100,
                    avg,
                    lo,
                    hi,
                    (delta < 0).sum(),
                    p,
                ]
            )
            for i in range(10):
                detail.append([label, region, i + 1, control[i], alt[i], delta[i]])
    for row, q in zip(table[1:], adjust([r[-1] for r in table[1:]])):
        row.append(q)
    compare(REF / "fixed_query.csv", table, 2)
    compare(DATA / "fixed_query_by_participant.csv", detail, 3)
    write(out / "fixed_query.csv", table)
    write(out / "fixed_query_by_participant.csv", detail)
    print(
        f"PASS fixed queries, changes of {table[1][5]:.2f} and {table[2][5]:.2f} percentage points (all images)"
    )
    return deltas


def comparisons(out, hits, good, deltas):
    sensors = read(DATA / "sensors.csv")
    repetitions = read(DATA / "full_repetitions.csv")
    rows = [
        ["family", "contrast", "metric", "delta_pp", "low", "high", "n_positive", "dz", "p", "q"]
    ]
    model_pairs = "Full-Early Full-NoMVNN Full-Lonly Full-abOnly Full-Whole Lonly-abOnly Full-Object Full-Surround Full-Shuffled Surround-Object Object-Shuffled Full-CLIPA Full-CLIPB CLIPA-CLIPB".split()
    for k in (1, 5):
        metric = f"top{k}"
        for contrast in model_pairs:
            left, right = contrast.split("-")
            rows.append(
                [
                    "models",
                    contrast,
                    metric,
                    *paired(100 * (hits[left, k] - hits[right, k]).mean(1)),
                ]
            )
        for contrast in ("Last2-Middle2", "Clean40-R40", "R80-R40", "R80-R4"):
            left, right = [
                participant(repetitions, metric, condition=c) for c in contrast.split("-")
            ]
            rows.append(["repeats", contrast, metric, *paired(100 * (left - right))])
        h = hits["Full", k]
        rows.append(
            [
                "quality",
                "Good-nonGood",
                metric,
                *paired(100 * (h[:, good].mean(1) - h[:, ~good].mean(1))),
            ]
        )
        for model in ("Full", "NoMVNN"):
            drops = {}
            for region in sorted({r["region"] for r in sensors}):
                f = dict(model=model, metric=metric, region=region)
                drops[region] = participant(sensors, "drop", **f)
                extra = drops[region] - participant(sensors, "random_drop", **f)
                rows.append(["sensors", model + "_" + region, metric, *paired(100 * extra)])
            rows.append(
                [
                    "occipital_frontal",
                    model,
                    metric,
                    *paired(100 * (drops["Occipital"] - drops["Frontal"])),
                ]
            )
    for name, values in deltas.items():
        rows.append(["candidates", name, "2afc", *paired(values)])
    for family in {r[0] for r in rows[1:]}:
        block = [r for r in rows[1:] if r[0] == family]
        for r, q in zip(block, adjust([v[-1] for v in block])):
            r.append(q)
    compare(REF / "paired_tests.csv", rows, 3)
    write(out / "paired_tests.csv", rows)
    print(
        "PASS 74 paired contrasts in six BH families, 1,024 sign flips, 50,000 participant resamples"
    )


def joint(out, hits, good):
    """Crossed bootstrap over participants and query identities. The candidate pool stays fixed."""
    rng = np.random.default_rng(SEED)

    def weights(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=20000) / n

    subs, all_q, yes, no = [weights(n) for n in (10, 200, int(good.sum()), int((~good).sum()))]

    def draw(values, prob):
        return np.einsum("ij,ij->i", subs @ values, prob)

    rows = [["contrast", "k", "delta_pp", "lo", "hi"]]
    for k in (1, 5):
        for name in ("Full-Early", "Full-NoMVNN", "Full-Whole", "Lonly-abOnly", "Good-nonGood"):
            if name == "Good-nonGood":
                h = hits["Full", k]
                sample = draw(h[:, good], yes) - draw(h[:, ~good], no)
                obs = h[:, good].mean() - h[:, ~good].mean()
            else:
                x, y = name.split("-")
                v = hits[x, k] - hits[y, k]
                sample, obs = draw(v, all_q), v.mean()
            rows.append([name, k, 100 * obs, *np.quantile(sample * 100, [0.025, 0.975])])
    compare(REF / "query_and_participant_bootstrap.csv", rows, 2)
    write(out / "joint_bootstrap.csv", rows)
    print("PASS 10 crossed intervals, 20,000 resamples")


def windows(out, hits):
    reps = read(DATA / "window_repetitions.csv")
    pos = read(DATA / "position.csv")
    header = ["contrast", "k", "delta_pp", "low95", "high95", "positive_n", "dz", "p", "p_holm"]
    early = [header]
    clean = [header]
    position = [["contrast", "k", "delta_pp", "lo", "hi", "dz", "positive_n", "p", "p_holm"]]
    for k in (1, 5):
        early.append(["Early-Pre", k, *paired((hits["Early", k] - hits["Pre", k]).mean(1) * 100)])
        for model in ("Pre", "Early"):
            a, b = [
                participant(reps, f"top{k}", model=model, condition=c) for c in ("Clean40", "R40")
            ]
            clean.append([model + "_Clean40-R40", k, *paired(100 * (a - b))])
        full, short = [
            participant(pos, f"{model}{k}_Middle2") - participant(pos, f"{model}{k}_Last2")
            for model in ("Full", "Early")
        ]
        for name, v in [("interaction", full - short), ("Full", full), ("Early", short)]:
            avg, lo, hi, _, dz, p = paired(v)
            position.append([name, k, avg, lo, hi, dz, int((v > 0).sum()), p])
    for block in (
        early[1:],
        clean[1:],
        [r for r in position[1:] if r[0] == "interaction"],
        [r for r in position[1:] if r[0] != "interaction"],
    ):
        for row, q in zip(block, adjust([r[-1] for r in block], holm=True)):
            row.append(q)
    for name, rows in [("early_pre", early), ("clean40", clean), ("position", position)]:
        compare(REF / f"{name}.csv", rows, 2)
        write(out / f"{name}.csv", rows)
    print("PASS Early versus Pre, Clean40 and sequence position, four Holm families")


def main():
    if not __debug__:
        raise RuntimeError("Re-run without -O so all checks are active.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "output")
    dest = ap.parse_args().out.resolve()
    if any(dest == p or p in dest.parents for p in (DATA, REF, ROOT / "training")) or dest == ROOT:
        raise ValueError("Use an output directory separate from repository inputs.")
    subprocess.run([sys.executable, "-B", str(ROOT / "training/check.py")], check=True)
    dest.mkdir(exist_ok=True, parents=True)
    hits, pairs = retrieve(dest)
    good = masks(dest, hits)
    deltas = fixed(dest, pairs, good)
    comparisons(dest, hits, good, deltas)
    joint(dest, hits, good)
    windows(dest, hits)
    from rsa import clusters

    clusters(dest)
    print("PASS core reproduction from archived model outputs and participant summaries")
    print("CSV output in", dest)


if __name__ == "__main__":
    main()
