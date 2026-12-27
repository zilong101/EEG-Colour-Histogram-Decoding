"""Run the paper's EEG preprocessing or a single participant/condition."""

from pathlib import Path
import sys, argparse, json
from check import T, A, cfg, check, feature_check
import numpy as np

sys.path.insert(0, str(T / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_subparsers(dest="cmd", required=True)
    pp = group.add_parser("prepare", help="Build one participant from official EEG files")
    pp.add_argument("participant", type=int, choices=range(1, 11))
    pp.add_argument(
        "--pre", action="store_true", help="Also build the independent prestimulus input"
    )
    tt = group.add_parser(
        "train", help="Model selection, three refits and retrieval on a CUDA device"
    )
    tt.add_argument("participant", type=int, choices=range(1, 11))
    tt.add_argument("condition", choices=cfg["conditions"])
    tt.add_argument(
        "--alternative-targets",
        action="store_true",
        help="Use newly extracted inputs in a separate output tree. These runs are not exact replications.",
    )
    a = parser.parse_args()
    check()
    from events import ROOT, RAW, FEATURES, audit, CH

    if (
        ROOT == T
        or T.is_relative_to(ROOT)
        or ROOT.is_relative_to(A)
        or ROOT.is_relative_to(T / "src")
    ):
        raise ValueError("Use a separate, writable work directory")
    s = a.participant
    subject = f"s{s:02}"
    for name in ("meta", "data", "results", "models"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    if a.cmd == "prepare":
        if not RAW.is_dir():
            raise FileNotFoundError(f"Provide trusted THINGS-EEG2 files in {RAW}")
        from prep import prep
        from verify import verify
        import pandas as pd

        print("Building event table", subject, flush=True)
        summary = audit(s)
        df = pd.read_csv(ROOT / f"meta/{subject}.csv")
        ids = json.loads((A / "split_ids.json").read_text())[subject]
        events = np.load(A / "event_ids.npz", allow_pickle=False)
        assert (A / "channels.txt").read_text().split() == CH
        for g in ids:
            assert np.array_equal(np.unique(df.image[df[g]]), ids[g]), g
            for j in range(1, 5):
                assert np.array_equal(
                    events[f"{subject}_ses{j}_{g}"], df.loc[(df.ses == j) & df[g], "event"]
                )
        assert summary["min_gap_ms"] >= 1200
        print("PASS image and event assignments", summary, flush=True)
        prep(s)
        verify(s)
        if a.pre:
            from prestimulus import run

            run(s)
        return
    c = a.condition
    if not (ROOT / f"data/{subject}/VERIFIED").is_file():
        raise RuntimeError("Run prepare first")
    if c == "Pre" and not (ROOT / f"data/prestim/{subject}/READY").is_file():
        raise RuntimeError("Run prepare with --pre")
    kind = "CLIP" if c.startswith("CLIP") else c if c in ["Whole", "abOnly", "Lonly"] else "Full"
    feature_check(FEATURES, kind, allow_new=a.alternative_targets)
    if c == "Pre":
        from train_prestimulus import t
    else:
        import train as t
    if not t.torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA device")
    assert t.SEEDS == cfg["seeds"] and t.BATCH == cfg["batch"]
    # The original trainer reuses partial histories. Keep a distinct identity for alternate targets.
    if a.alternative_targets:
        import hashlib

        digest = hashlib.sha256()
        for prefix in ("train", "test"):
            digest.update((FEATURES / f"{prefix}_{kind}.npy").read_bytes())
        exp = ROOT / "alternative" / digest.hexdigest()
        print("ALTERNATIVE RUN", exp)
    else:
        exp = ROOT
    t.OUTPUT = exp
    t.run(s, c)
    print((exp / f"results/{c}/{subject}/done.json").read_text())


if __name__ == "__main__":
    main()
