"""Only the input loader changes for the independent before-trigger control."""

import train as t
from events import ROOT, VAL
import sys, torch, numpy as np


def data(s, c, g):
    assert c == "Pre"
    d = ROOT / f"data/prestim/s{s:02}"
    assert (d / "READY").exists()
    ids = np.load(ROOT / f"data/s{s:02}/{g}_ids.npy")
    if g == "val":
        assert np.array_equal(ids, np.sort(VAL))
    if g == "fit":
        assert not np.isin((ids - 1) // 10, (VAL - 1) // 10).any()
    if g in ("refit", "test"):
        assert np.array_equal(ids, np.arange(1, 16541 if g == "refit" else 201))
    x = np.load(d / f"{g}.npy")
    assert x.shape == (len(ids), 63, 50) and np.isfinite(x).all() and x.dtype == np.float32
    return torch.from_numpy(x).cuda(), ids


t.data = data
t.CONDITIONS = ["Pre"]
