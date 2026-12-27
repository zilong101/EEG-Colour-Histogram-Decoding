from pathlib import Path
import numpy as np, pandas as pd, json, struct
import os

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("EEG_WORK", PACKAGE / "work")).expanduser().resolve()
RAW = Path(os.environ.get("THINGS_RAW", PACKAGE / "input" / "Raw_data")).expanduser().resolve()
FEATURES = (
    Path(os.environ.get("THINGS_FEATURES", PACKAGE / "input" / "features")).expanduser().resolve()
)
CH = "Fp1 Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 F2 F4 F6 F8 FT9 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 FT10 T7 C5 C3 C1 Cz C2 C4 C6 T8 TP9 TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 TP10 P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2".split()
rng = np.random.default_rng(20261222)
VAL = rng.choice(1654, 200, replace=False) * 10 + rng.integers(0, 10, 200) + 1


def rawfile(s, j, part):
    return RAW / f"sub-{s:02}/ses-{j:02}/raw_eeg_{part}.npy"


def stim_only(path):
    # Official THINGS-EEG2 files contain pickled dictionaries. Use trusted files only.
    a = np.load(path, allow_pickle=True).item()
    assert a["ch_names"][-1] == "stim" and a["sfreq"] == 1000
    return a["raw_eeg_data"][-1].copy()


def locate(stim):
    t = np.flatnonzero((stim[1:] != 0) & (stim[:-1] == 0)) + 1
    return t, stim[t].astype(int)


def pick(ids, allowed, limit):
    chosen = np.zeros(len(ids), bool)
    rows = np.flatnonzero(allowed)
    rows = rows[np.argsort(ids[rows], kind="stable")]
    _, starts, counts = np.unique(ids[rows], return_index=True, return_counts=True)
    for n in np.unique(counts):
        offsets = np.random.RandomState(20200220).permutation(n)[:limit]
        chosen[rows[starts[counts == n, None] + offsets]] = True
    return chosen


def table(s, j, part):
    train = part == "training"
    stim = stim_only(rawfile(s, j, part))
    t, y = locate(stim)
    assert len(t) == (16800 if train else 4080) and t[0] >= 200 and t[-1] + 1000 <= len(stim)
    k = np.arange(len(t))
    seq = k // 20
    pos = k % 20 + 1
    block = 56 if train else 51
    probe = y == 99999
    assert (
        probe.sum() == (90 if train else 24)
        and y.min() > 0
        and y[~probe].max() <= (16540 if train else 200)
    )
    d = np.diff(t)
    assert np.all((d > 1200) == (pos[:-1] == 20))
    near = np.zeros(len(y), bool)
    for gap in range(1, 20):
        same = (seq[gap:] == seq[:-gap]) & (t[gap:] - t[:-gap] < 1000)
        rep = y[gap:] == y[:-gap]
        near[gap:] |= same & (rep | probe[:-gap])
        near[:-gap] |= same & (rep | probe[gap:])

    def contains(a):
        return np.repeat(a.reshape(-1, 20).any(axis=1), 20)

    v = np.isin(y, VAL) & train
    held = np.isin((y - 1) // 10, (VAL - 1) // 10) & train
    bad = contains(v)
    dev = pick(y, ~probe & ~bad & ~held & train, 2)
    common = pick(y, ~probe, 2 if train else 20)
    assert common.sum() == (16540 if train else 4000)
    return pd.DataFrame(
        dict(
            sub=s,
            ses=j,
            part=part,
            event=k + 1,
            run=seq // block + 1,
            sequence=seq + 1,
            seq_in_run=seq % block + 1,
            position=pos,
            onset=t,
            image=y,
            probe=probe,
            prev_ms=np.r_[-1, d],
            next_ms=np.r_[d, -1],
            probe_seq=contains(probe),
            near_repeat_or_probe=near,
            held_concept=held,
            val_seq=bad,
            fit=dev,
            val=common & v,
            refit=common & train,
            test=common & (not train),
        )
    )


def audit(s):
    a = pd.concat(
        [table(s, j, p) for j in range(1, 5) for p in ("training", "test")], ignore_index=True
    )
    ct = np.bincount(a.image[a.fit], minlength=100000)
    a["fit"] &= ct[a.image] >= 2
    for split, n, rep in [("val", 200, 4), ("refit", 16540, 4), ("test", 200, 80)]:
        counts = a.image[a[split]].value_counts()
        assert len(counts) == n and counts.eq(rep).all()
    assert set(a.image[a.val]) == set(VAL)
    assert not (a.fit & (a.held_concept | a.val_seq | a.probe)).any()
    assert set((a.image[a.fit] - 1) // 10).isdisjoint((a.image[a.val] - 1) // 10)
    assert ((a.image[a.fit] - 1) // 10).nunique() == 1454
    gaps = []
    for j, b in a[a.part == "training"].groupby("ses"):
        assert not set(b.sequence[b.val]) & set(b.sequence[b.fit])
        x = b.onset[b.fit].to_numpy()
        z = b.onset[b.image.isin(VAL)].to_numpy()
        ii = np.searchsorted(x, z)
        xx = np.r_[-(10**12), x, 10**12]
        gaps.append(int(np.minimum(z - xx[ii], xx[ii + 1] - z).min()))
    assert min(gaps) >= 1200
    b = a[a.test]
    clean = b[~b.near_repeat_or_probe].groupby(["image", "ses"]).size()
    assert len(clean) == 800 and clean.min() >= 10
    a.to_csv(ROOT / f"meta/s{s:02}.csv", index=False)
    return dict(
        sub=s,
        n_fit=a.image[a.fit].nunique(),
        fit_events=int(a.fit.sum()),
        min_gap_ms=min(gaps),
        min_soa_ms=int(a.next_ms[a.next_ms > 0].min()),
        min_clean_test=int(clean.min()),
        short_soa=int(((a.next_ms > 0) & (a.next_ms < 200) & ~a.probe).sum()),
    )
