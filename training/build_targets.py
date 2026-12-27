"""Optional feature extraction from locally obtained images and checkpoints."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
from check import image_names, rows
from image_targets import histogram


def segment(paths, checkpoint, device):
    import cv2
    from segment_anything import SamPredictor, sam_model_registry
    from skimage.color import rgb2lab

    predictor = SamPredictor(
        sam_model_registry["vit_h"](checkpoint=str(checkpoint)).to(device).eval()
    )
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        predictor.set_image(rgb)
        h, w = rgb.shape[:2]
        box = np.array([[0.1 * w, 0.1 * h, 0.9 * w, 0.9 * h]])
        masks, scores, _ = predictor.predict(
            point_coords=None, point_labels=None, box=box, multimask_output=True
        )
        mask = masks[np.argmax(scores)]
        lab = rgb2lab(rgb.astype("f4") / 255.0)
        vector = np.r_[histogram(lab[mask]), histogram(lab[~mask])].astype("f4")
        yield vector, mask


def clip(paths, checkpoint, device, batch_size):
    from PIL import Image
    import torch, open_clip

    model, _, transform = open_clip.create_model_and_transforms(
        "ViT-H-14", pretrained=str(checkpoint)
    )
    model = model.to(device).eval()
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start : start + batch_size]:
                with Image.open(path) as image:
                    images.append(transform(image.convert("RGB")))
            x = model.encode_image(torch.stack(images).to(device)).float()
            x = x / (x.norm(dim=-1, keepdim=True) + 1e-12)
            yield from x.cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["sam", "clip"])
    p.add_argument("partition", choices=["train", "test"])
    p.add_argument("images", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args()
    if not a.checkpoint.is_file():
        p.error("Supply a trusted local model checkpoint")
    if a.batch_size <= 0:
        p.error("Batch size must be positive")
    names = image_names(a.images, a.partition)
    paths = [a.images / r for r in names]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    a.output.mkdir(parents=True, exist_ok=True)
    kind = "Full" if a.method == "sam" else "CLIP"
    target = a.output / f"{a.partition}_{kind}.npy"
    maskfile = a.output / "original.npz"
    keep_masks = a.method == "sam" and a.partition == "test"
    if target.exists() or (keep_masks and maskfile.exists()):
        p.error("Use a new output folder. Existing files are never replaced.")
    if a.method == "sam":
        vectors, masks = [], []
        for i, (v, m) in enumerate(segment(paths, a.checkpoint, a.device), 1):
            vectors.append(v)
            if keep_masks:
                masks.append(m)
            if i % 100 == 0:
                print(f"{i}/{len(paths)}", flush=True)
        if keep_masks:
            with maskfile.open("xb") as f:
                np.savez_compressed(f, masks=np.stack(masks))
    else:
        vectors = list(clip(paths, a.checkpoint, a.device, a.batch_size))
    x = np.stack(vectors).astype("f4")
    assert x.shape == (len(paths), 512 if kind == "Full" else 1024) and np.isfinite(x).all()
    with target.open("xb") as f:
        np.save(f, x)
    digest = hashlib.sha256(x.tobytes()).hexdigest()
    expected = next(
        r["sha256_c_order_values"] for r in rows("features.csv") if r["name"] == target.name
    )
    print(
        target,
        digest,
        "EXACT" if digest == expected else "ALTERNATIVE. New inputs differ from the archive.",
    )


if __name__ == "__main__":
    main()
