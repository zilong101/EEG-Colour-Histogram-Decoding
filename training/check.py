"""Read-only package audit. Requires NumPy only. Do not disable assertions."""

from pathlib import Path
import csv, json, hashlib, argparse, sys
import numpy as np

T = Path(__file__).resolve().parent
A = T / "reference"
cfg = json.loads((T / "settings.json").read_text())


def rows(p):
    with (A / p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def feature_check(folder, kind=None, allow_new=False):
    for row in rows("features.csv"):
        if kind and row["name"].split("_", 1)[1] != kind + ".npy":
            continue
        p = Path(folder) / row["name"]
        if not p.exists():
            raise FileNotFoundError(f"External input required: {p}")
        z = np.load(p, allow_pickle=False)
        assert z.shape == (int(row["rows"]), int(row["columns"])) and z.dtype == row["dtype"], p
        assert np.isfinite(z).all(), p
        digest = hashlib.sha256(z.tobytes(order="C")).hexdigest()
        if digest != row["sha256_c_order_values"]:
            if not allow_new:
                raise ValueError(
                    f"Different targets: {p}. See training/README.md before using new targets."
                )
            print("ALTERNATIVE feature values", p.name, digest)
            continue
        print("PASS external feature values", p.name)


def image_names(root, partition):
    """Reconstruct 1-based order without redistributing image paths or annotations."""
    ref = json.loads((A / "image_order.json").read_text())[partition]
    names = sorted(
        p.relative_to(root).as_posix()
        for p in root.glob("*/*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".png"}
    )
    digest = hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()
    if len(names) != ref["rows"] or digest != ref["sha256_relative_paths"]:
        raise ValueError(
            f"{partition} image order mismatch in {root}. Use the original extracted image folders."
        )
    return names


def check_masks(folder):
    """Verify locally supplied masks by pixel hash, independently of the zip metadata."""
    for tag in ("original", "gs1", "gs2"):
        path = folder / (tag + ".npz")
        if tag != "original" and not path.exists():
            continue
        expected = [r for r in rows("mask_hashes.csv") if r["set"] == tag]
        with np.load(path, allow_pickle=False) as f:
            masks = f["masks"]
        assert len(expected) == 200 and masks.shape == (200, 500, 500) and masks.dtype == np.bool_
        mismatched = [
            i
            for i, (row, m) in enumerate(zip(expected, masks), 1)
            if int(row["image_id"]) != i
            or hashlib.sha256(m.tobytes()).hexdigest() != row["sha256_bool_C"]
        ]
        if mismatched:
            raise ValueError(f"{tag}: different mask pixels at image IDs {mismatched}")
        if tag == "original":
            np.testing.assert_allclose(
                masks.mean((1, 2)),
                [float(r["mask_fraction"]) for r in rows("ratings.csv")],
                rtol=0,
                atol=1e-7,
            )
        print("PASS 200 exact masks", tag)


def check():
    if not __debug__:
        raise RuntimeError("Run Python without -O")
    for line in (T / "SHA256SUMS").read_text().splitlines():
        h, n = line.split("  ", 1)
        assert hashlib.sha256((T / n).read_bytes()).hexdigest() == h, n
    for p in [*T.glob("*.py"), *(T / "src").glob("*.py")]:
        compile(p.read_text(), p.name, "exec")
    assert set(json.loads((A / "image_order.json").read_text())) == {"train", "test"}
    records = rows("mask_hashes.csv")
    assert len(records) == 600 and {(r["set"], int(r["image_id"])) for r in records} == {
        (tag, i) for tag in ("original", "gs1", "gs2") for i in range(1, 201)
    }
    q = rows("ratings.csv")
    assert len(q) == 200 and sum(x["A"] == x["B"] for x in q) == 184
    assert [
        sum(x["original_consensus"] == g for x in q) for g in ["Good", "Partial", "Failed"]
    ] == [149, 32, 19]
    for i, x in enumerate(q, 1):
        area = float(x["mask_fraction"])
        assert int(x["image_id"]) == i and 0 <= area <= 1
        assert (x["auto_keep"] == "True") == (
            0.02 <= area <= 0.90 and float(x["predicted_iou"]) >= 0.85
        )
    print(
        "PASS reference checksums, 600 mask fingerprints and 200 sets of ratings (pixels require --masks)"
    )
    rng = np.random.default_rng(cfg["validation_seed"])
    v = np.sort(rng.choice(1654, 200, replace=False) * 10 + rng.integers(0, 10, 200) + 1)
    splits = json.loads((A / "split_ids.json").read_text())
    maps = np.load(A / "surround_ids.npz", allow_pickle=False)
    events = np.load(A / "event_ids.npz", allow_pickle=False)
    assert len(splits) == 10 and len(maps.files) == 120 and len(events.files) == 160
    for s in range(1, 11):
        k = f"s{s:02}"
        ids = splits[k]
        assert np.array_equal(ids["val"], v)
        assert np.array_equal(ids["refit"], np.arange(1, 16541))
        assert np.array_equal(ids["test"], np.arange(1, 201))
        fit = np.array(ids["fit"])
        assert np.array_equal(fit, np.unique(fit)) and 14102 <= len(fit) <= 14138
        assert not np.isin((fit - 1) // 10, (v - 1) // 10).any()
        for g, code in cfg["split_codes"].items():
            x = np.array(ids[g])
            for seed in cfg["seeds"]:
                rnd = np.random.default_rng(
                    [cfg["shuffle_seed_prefix"], seed, code, s if g == "fit" else 0]
                )
                assert np.array_equal(maps[f"{k}_{g}_{seed}"], x[rnd.permutation(len(x))])
            a = [events[f"{k}_ses{j}_{g}"] for j in range(1, 5)]
            assert all(
                np.all(np.diff(b) > 0)
                and b.min() >= 1
                and b.max() <= (4080 if g == "test" else 16800)
                for b in a
            )
            expected = {
                "fit": int(rows("split_audit.csv")[s - 1]["fit_events"]),
                "val": 800,
                "refit": 66160,
                "test": 16000,
            }
            assert sum(map(len, a)) == expected[g]
            if g == "fit":
                for j, b in enumerate(a, 1):
                    vv = events[f"{k}_ses{j}_val"]
                    assert not np.isin((b - 1) // 20, (vv - 1) // 20).any()
    ep = rows("selected_epochs.csv")
    assert len(ep) == 120 and {(int(x["participant"]), x["condition"]) for x in ep} == {
        (s, c) for s in range(1, 11) for c in cfg["conditions"]
    }
    for x in ep:
        choices = [int(x[f"selected_{s}"]) for s in cfg["seeds"]]
        assert (
            min(choices) >= 1
            and max(choices) <= cfg["max_epochs"]
            and np.median(choices) == int(x["refit_epochs"])
        )
    print("PASS 10 participants, 160 event lists, 120 surround permutations and 120 epoch budgets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=Path, help="Optional external directory of all ten exact feature arrays"
    )
    parser.add_argument(
        "--masks", type=Path, help="Directory with original.npz and optional gs1.npz, gs2.npz"
    )
    parser.add_argument(
        "--images",
        type=Path,
        nargs=2,
        metavar=("TRAIN", "TEST"),
        help="Verify image order with the two original image roots",
    )
    args = parser.parse_args()
    if args.images:
        train, test = (
            image_names(folder, part) for folder, part in zip(args.images, ("train", "test"))
        )

        def labels(paths):
            return [Path(s).parent.name.split("_", 1)[1] for s in paths]

        tr, te = labels(train), labels(test)
        assert len(set(tr)) == 1654 and len(set(te)) == 200 and not set(tr).intersection(te)
        assert all(len(set(tr[i : i + 10])) == 1 for i in range(0, len(tr), 10))
        print("PASS 16,740 local image paths and disjoint concepts")
    check()
    if args.masks:
        check_masks(args.masks)
    if args.features:
        feature_check(args.features)
