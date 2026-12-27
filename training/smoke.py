"""CPU-only model and preprocessing checks with artificial data, no training or downloads."""

import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.discriminant_analysis import _cov
from check import cfg, check

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import train, prep, prestimulus


def main():
    check()
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(63, 1300)).astype("f4")
    ch = list(range(63))
    ts = np.array([200])
    for interval in (171, 197, 200, 205):
        changed = raw.copy()
        changed[:, 200 + interval :] += 10
        full, early, base = prep.extract(raw, ch, ts, np.array([interval]))
        other, limited, _ = prep.extract(changed, ch, ts, np.array([interval]))
        assert not np.array_equal(full, other)
        np.testing.assert_array_equal(early, limited)
    changed[:, 200:] = np.nan
    np.testing.assert_array_equal(
        prestimulus.samples(raw, ch, ts), prestimulus.samples(changed, ch, ts)
    )
    for values in (full, early):
        x = values[:, :, 50:] - base[:, :, None]
        np.testing.assert_allclose(
            prep.covs(x)[0], _cov(x[0].T.astype("f8"), shrinkage="auto"), atol=1e-10
        )
    for c in cfg["conditions"]:
        train.seed_all(42)
        net = train.Pair(c)
        x = torch.randn(3, 63, 50 if c in ("Early", "Pre") else 250)
        y = torch.randn(3, 1024 if c.startswith("CLIP") else 512)
        scores = net(x, y)
        assert scores.shape == (3, 3)
        loss = net.loss(scores)
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(net.log_scale.grad)
    print("PASS synthetic Early and Pre boundaries, covariance, 12 models and loss gradients")


if __name__ == "__main__":
    main()
