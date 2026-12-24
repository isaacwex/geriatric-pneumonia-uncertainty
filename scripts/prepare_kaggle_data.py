"""
Shrink the training data for Kaggle without changing what the models see.

The training pipeline starts with  Image.open(p).convert("RGB")  followed by
transforms.Resize((256, 256)), and every later step (flip, rotation, shift, centre crop)
works on that 256 x 256 image. This script performs exactly those first two steps once and
saves the result as PNG (lossless). On the 256 x 256 copy, Resize((256, 256)) does nothing,
so training on the copy is identical to training on the originals. The script checks this
on a sample of images before it finishes.

Folder layout, group folders and file names are kept (only the extension becomes .png).
Greyscale images are stored as single-channel PNG; .convert("RGB") restores them exactly.

Jupyter: run this cell, then in a new cell
    run(r"<dataset root>", r"<dataset root>")
Command line:
    python prepare_kaggle_data.py "<dataset root>" "<dataset root>"
Then zip the output folder and upload it to Kaggle as a dataset.
"""
import os, sys, random, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image

SPLITS = ("Train", "Training", "Validation", "Testing")
EXTS = (".png", ".jpg", ".jpeg")


def _shrink(args):
    src, dst = args
    if os.path.exists(dst):
        return 0
    try:
        img = Image.open(src).convert("RGB")
        img = img.resize((256, 256), Image.BILINEAR)   # what transforms.Resize((256, 256)) does to a PIL image
        a = np.asarray(img)
        if (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all():
            img = Image.fromarray(a[..., 0], mode="L")    # identical after .convert("RGB")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        img.save(dst, format="PNG")
        return 1
    except Exception as e:
        print("FAILED", src, e)
        return -1


def _pairs(src_root, dst_root, include_testing):
    out = []
    for split in SPLITS:
        if split == "Testing" and not include_testing:
            continue
        top = os.path.join(src_root, split)
        if not os.path.isdir(top):
            continue
        for r, _, files in os.walk(top):
            for fn in files:
                if fn.lower().endswith(EXTS):
                    rel = os.path.relpath(os.path.join(r, fn), src_root)
                    out.append((os.path.join(src_root, rel), os.path.join(dst_root, os.path.splitext(rel)[0] + ".png")))
    return out


def _verify(pairs, n=200):
    import torch
    from torchvision import transforms
    t = transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor()])
    worst = 0.0
    for src, dst in random.Random(0).sample(pairs, min(n, len(pairs))):
        a = t(Image.open(src).convert("RGB"))
        b = t(Image.open(dst).convert("RGB"))
        worst = max(worst, (a - b).abs().max().item())
    return worst


def run(src_root, dst_root, include_testing=False, workers=None):
    pairs = _pairs(src_root, dst_root, include_testing)
    print(f"{len(pairs):,} images to process from {src_root}")
    t0 = time.time(); done = failed = 0
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for k, r in enumerate(ex.map(_shrink, pairs, chunksize=64), 1):
                done += r == 1; failed += r == -1
                if k % 2000 == 0:
                    el = time.time() - t0
                    print(f"  {k:,}/{len(pairs):,}  ({el/60:.0f} min elapsed, ~{el/k*(len(pairs)-k)/60:.0f} min left)")
    except Exception as e:   # e.g. process pools not available inside some Jupyter setups on Windows
        print("Parallel processing unavailable, continuing on one core:", e)
        for k, p in enumerate(pairs, 1):
            r = _shrink(p); done += r == 1; failed += r == -1
            if k % 2000 == 0: print(f"  {k:,}/{len(pairs):,}")
    size = sum(os.path.getsize(d) for _, d in pairs if os.path.exists(d)) / 1e9
    print(f"Done: {done:,} written, {failed} failed, {size:.1f} GB in {dst_root} ({(time.time()-t0)/60:.0f} min)")
    try:
        worst = _verify(pairs)
        print(f"Check on 200 random images: largest pixel difference after the training transform = {worst:.6f} "
              f"({'identical' if worst == 0 else 'NOT identical - do not use this copy'})")
    except ImportError:
        print("torch/torchvision not installed here, so the identity check was skipped.")
    for split in SPLITS:
        d = os.path.join(dst_root, split)
        if os.path.isdir(d):
            n = sum(len([f for f in fs if f.endswith('.png')]) for _, _, fs in os.walk(d))
            print(f"  {split}: {n:,} images")


if __name__ == "__main__" and len(sys.argv) >= 3 and not any("ipykernel" in a for a in sys.argv):
    run(sys.argv[1], sys.argv[2], include_testing="--testing" in sys.argv)
