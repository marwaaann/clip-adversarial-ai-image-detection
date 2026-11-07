"""
STEP 2 -- Turn every image into a CLIP embedding (512 numbers).

CLIP already "understands" images from 400M image-text pairs. We don't
train it; we just ask it to describe each image as 512 numbers. Step 3
then learns a simple rule on top of those numbers.

This step has NO gradients, so we can go fast:
  - FEATURE_BATCH_SIZE (128) instead of BATCH_SIZE (16)
  - fp16 autocast, which roughly doubles speed on your RTX 3050
Features are converted back to float32 before saving, so Step 3 sees
normal numbers. (Steps 4-6 keep fp32 + BATCH_SIZE, because attacks need
exact gradients.)

Output: results/clip_features.npz  (X_train, y_train, X_test, y_test)

Run:  python step2_extract_features.py
First run downloads the CLIP weights (~350 MB).
120,000 images takes roughly 10-20 minutes on a 4 GB GPU.
"""
import time
from pathlib import Path

import numpy as np
import torch

import config
from models import DEVICE, load_clip_encoder, load_split, make_loader


@torch.no_grad()   # no gradients needed here -> faster, less memory
def extract(encoder, dataset, name):
    """CLIP embeddings for one split. Runs in fp16, returns float32."""
    loader = make_loader(dataset, batch_size=config.FEATURE_BATCH_SIZE)
    feats, labels = [], []
    total, done, last, t0 = len(dataset), 0, 0, time.time()
    use_amp = DEVICE.type == "cuda"          # fp16 only makes sense on the GPU

    for images, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            f = encoder(images.to(DEVICE))
        feats.append(f.float().cpu().numpy())    # .float() = back to float32
        labels.append(y.numpy())

        done += len(y)
        if done - last >= 10000 or done == total:
            last = done
            el = time.time() - t0
            print(f"  [{name}] {done}/{total} images | {done / el:.0f} img/s | {el:.0f} s elapsed")

    return np.concatenate(feats), np.concatenate(labels)


def main():
    Path(config.RESULTS_DIR).mkdir(exist_ok=True)
    print("Device:", DEVICE, "| feature batch size:", config.FEATURE_BATCH_SIZE)

    train_ds, test_ds = load_split("train"), load_split("test")
    print("Classes:", train_ds.class_to_idx)          # expect {'FAKE': 0, 'REAL': 1}
    print("Train images:", len(train_ds), "| Test images:", len(test_ds))

    encoder = load_clip_encoder()
    print("CLIP loaded.\n")

    t0 = time.time()
    X_train, y_train = extract(encoder, train_ds, "train")
    X_test, y_test = extract(encoder, test_ds, "test")
    total_min = (time.time() - t0) / 60
    print(f"\nExtracted all features in {total_min:.1f} min")
    print("X_train shape:", X_train.shape, X_train.dtype,      # (100000, 512) float32
          "| X_test shape:", X_test.shape, X_test.dtype)       # ( 20000, 512) float32

    out = Path(config.RESULTS_DIR) / "clip_features.npz"
    np.savez(out, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
    print("Saved ->", out, f"({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
