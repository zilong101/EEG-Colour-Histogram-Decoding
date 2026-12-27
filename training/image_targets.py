"""Check the stored regional test histograms or derive marginal targets. No training."""

import argparse
from check import image_names, feature_check
from pathlib import Path
import numpy as np


def marginal(x):
    v = x.reshape(-1, 2, 4, 8, 8)
    for axis in [(3, 4), 2]:
        yield np.broadcast_to(v.mean(axis, keepdims=True), v.shape).reshape(-1, 512).astype("f4")


def histogram(pixels):
    from scipy.ndimage import gaussian_filter

    h = np.histogramdd(
        pixels.reshape(-1, 3), bins=(4, 8, 8), range=((0, 100), (-128, 128), (-128, 128))
    )[0]
    h = gaussian_filter(h, 0.5)
    return (h / h.sum()).ravel() if h.sum() else np.zeros(256)


def as_lab(path):
    import cv2
    from skimage.color import rgb2lab

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return rgb2lab(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype("f4") / 255.0)


def test_rows(images, mask_path):
    masks = np.load(mask_path, allow_pickle=False)["masks"]
    assert masks.shape == (200, 500, 500) and masks.dtype == np.bool_
    for name, m in zip(image_names(images, "test"), masks):
        lab = as_lab(images / name)
        yield np.r_[histogram(lab[m]), histogram(lab[~m])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ch = sub.add_parser("check-test")
    ch.add_argument("test_images", type=Path)
    ch.add_argument("test_full", type=Path)
    ch.add_argument("masks", type=Path, help="Path to original.npz")
    ma = sub.add_parser("marginals")
    ma.add_argument("features", type=Path)
    wh = sub.add_parser("whole")
    wh.add_argument("training_images", type=Path)
    wh.add_argument("test_images", type=Path)
    wh.add_argument("features", type=Path)
    a = parser.parse_args()
    if a.cmd == "check-test":
        x = np.load(a.test_full, allow_pickle=False)
        assert x.shape == (200, 512)
        y = np.stack(list(test_rows(a.test_images, a.masks)))
        err = np.max(abs(x - y))
        assert err <= 1e-6, err
        print("PASS 200 test masks, maximum absolute bin error", err)
        return
    a.features.mkdir(parents=True, exist_ok=True)
    if a.cmd == "marginals":
        feature_check(a.features, "Full", allow_new=True)
    for tag in ["train", "test"]:
        if a.cmd == "marginals":
            values = zip(
                ["Lonly", "abOnly"],
                marginal(np.load(a.features / f"{tag}_Full.npy", allow_pickle=False)),
            )
        else:
            root = a.training_images if tag == "train" else a.test_images
            rows = image_names(root, tag)
            x = np.stack([histogram(as_lab(root / name)) for name in rows]).astype("f4")
            values = [("Whole", np.pad(x, ((0, 0), (0, 256))))]
        for k, v in values:
            with (a.features / f"{tag}_{k}.npy").open("xb") as f:
                np.save(f, v)
    for k in ["Lonly", "abOnly"] if a.cmd == "marginals" else ["Whole"]:
        feature_check(a.features, k, allow_new=True)


if __name__ == "__main__":
    main()
