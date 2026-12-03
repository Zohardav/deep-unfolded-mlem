"""Generate NEW rectangle data or user-supplied natural-image crops; never paper data."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from data_and_operators import ConvolutionOperator, gaussian_psf
from repro.data import file_hash
from repro.run import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--images", type=Path, help="Recursively read licensed local PNG/JPEG files")
    p.add_argument("--test-only", action="store_true", help="Natural-image OOD evaluation without retraining")
    p.add_argument("--sizes", nargs=3, type=int, default=[512, 128, 128], metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--seed", type=int, default=20260920)
    p.add_argument("--sigma", type=float, default=2.2)
    p.add_argument("--exposure", type=float, default=5000.)
    p.add_argument("--background", type=float, default=0.)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Output already exists; preserve data provenance")
    if a.size < 8 or min(a.sizes) < 1 or a.exposure <= 0 or a.sigma <= 0 or a.background < 0:
        raise ValueError("Invalid generation parameters")
    rng = np.random.default_rng(a.seed)
    psf = gaussian_psf(9, a.sigma); op = ConvolutionOperator(psf)
    files = []
    if a.images:
        files = sorted(p for p in a.images.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        digests = [file_hash(f) for f in files]
        if len(set(digests)) != len(digests):
            raise ValueError("Duplicate image bytes found; deduplicate source images before splitting")
        rng.shuffle(files)
        if not files or (not a.test_only and len(files) < sum(a.sizes)):
            raise ValueError("Insufficient images for requested source-disjoint partitions")
    if a.test_only and not a.images:
        raise ValueError("--test-only requires --images")
    sizes = [("test", len(files))] if a.test_only else list(zip(("train", "validation", "test"), a.sizes))
    meta = {"status": "new_data_not_submitted_experiment", "seed": a.seed, "shape": [a.size, a.size],
            "kind": "natural_center_crop" if a.images else "random_weighted_rectangle_frame",
            "exposure": a.exposure, "background": a.background, "psf": {"size": 9, "sigma": a.sigma},
            "source_files": {}, "preprocessing": "EXIF transpose, PIL L grayscale, one center crop, no resize, unit mass; no augmentation",
            "note": "Group near-duplicate photos/scenes before this tool; byte hashes cannot detect semantic overlap."}
    a.output.mkdir(parents=True)
    offset = 0
    for split, n in sizes:
        truth = np.zeros((n, 1, a.size, a.size), np.float32); entries = []
        for index in range(n):
            if a.images:
                path = files[offset+index]
                with Image.open(path) as im:
                    im = ImageOps.exif_transpose(im).convert("L")
                    if min(im.size) < a.size:
                        raise ValueError(f"Image too small for crop: {path.name}")
                    x, y = (im.width-a.size)//2, (im.height-a.size)//2
                    q = np.asarray(im.crop((x, y, x+a.size, y+a.size)), dtype=np.float32)
                entries.append({"path": str(path.relative_to(a.images)), "sha256": file_hash(path)})
            else:
                q = truth[index, 0]
                x, y = rng.integers(1, a.size//2, 2)
                w = rng.integers(3, a.size-x); h = rng.integers(3, a.size-y)
                q[y:y+h, x] = rng.uniform(.8, 1.2, h); q[y:y+h, x+w-1] = rng.uniform(.8, 1.2, h)
                q[y, x:x+w] = rng.uniform(.8, 1.2, w); q[y+h-1, x:x+w] = rng.uniform(.8, 1.2, w)
            if q.sum() <= 0:
                raise ValueError("Zero-mass crop; supply a nonempty image")
            truth[index, 0] = q / q.sum()
        counts = rng.poisson(a.exposure * (op.forward(torch.from_numpy(truth)).numpy() + a.background)).astype(np.float32)
        np.savez_compressed(a.output / f"{split}.npz", truth=truth, counts=counts, psf=psf.numpy(),
                            exposure=np.array(a.exposure), background=np.array(a.background))
        meta["source_files"][split] = entries; offset += n
    write_json(a.output / "dataset.json", meta)
    print(json.dumps({"output": str(a.output), "splits": dict(sizes), "status": meta["status"]}))


if __name__ == "__main__":
    main()
