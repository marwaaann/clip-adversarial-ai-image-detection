"""
STEP 1 -- Download both datasets, ready to use. One command.

  A) CIFAKE  (from the Hugging Face mirror "dragonintelligence/CIFAKE-image-dataset")
     The FULL dataset this time:
     -> data_cifake/train/REAL, data_cifake/train/FAKE   (50,000 + 50,000)
        data_cifake/test/REAL,  data_cifake/test/FAKE    (10,000 + 10,000)

  B) Tiny-GenImage  (Hugging Face "TheKernel01/Tiny-GenImage", a small copy of GenImage)
     We STREAM it, so we do not download the full 8 GB; we only take what we need:
     -> data_genimage_test/FAKE   GENIMAGE_PER_GENERATOR images per generator
        data_genimage_test/REAL   the same number of reals in total (exactly 50/50)
     Images are centre-cropped and resized to 32x32 so they match CIFAKE.
     File names keep the generator, e.g. FAKE/Midjourney_0007.png

     It reads the "validation" split first. If a generator is still short when that
     split ends, it carries on into the "train" split to fill only the gaps.

Why GenImage? Your models are trained on CIFAKE (fakes from Stable Diffusion 1.4
only). GenImage tests them on fakes from generators they NEVER saw
(Midjourney, BigGAN, GLIDE ...). That is the "generalisation" result.

Run:  python step1_download_datasets.py
Needs internet. Saving the 120,000 CIFAKE images takes about 2.5 minutes;
progress is printed every 5,000 images. The GenImage part is the slower one,
because it streams.
"""
import random
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from PIL import Image

import config

random.seed(config.SEED)

# names from the Tiny-GenImage dataset card (used if the stream doesn't carry them)
GENIMAGE_GENERATORS = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]


def to_32x32(img: Image.Image) -> Image.Image:
    """Centre-crop to a square, then shrink to 32x32 (same size as CIFAKE)."""
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s))
    return img.resize((32, 32), Image.LANCZOS)


# ============================================================ A) CIFAKE
def download_cifake():
    out_root = Path(config.CIFAKE_DIR)
    if out_root.exists():
        print(f"[CIFAKE] '{out_root}' already exists -> skipping (delete it to rebuild)")
        return

    print("[CIFAKE] downloading the full dataset ...")
    ds = load_dataset("dragonintelligence/CIFAKE-image-dataset")
    print("[CIFAKE] splits:", {k: len(v) for k, v in ds.items()})

    plan = {"train": config.TRAIN_PER_CLASS, "test": config.TEST_PER_CLASS}
    # the mirror should have 'train' and 'test'; if the test split has another name, use it
    other = [k for k in ds if k != "train"]
    split_source = {"train": "train", "test": "test" if "test" in ds else other[0]}
    for split, n_per_class in plan.items():
        part = ds[split_source[split]]
        names = part.features["label"].names            # e.g. ['FAKE', 'REAL']
        labels = part["label"]
        for class_id, class_name in enumerate(names):
            folder = out_root / split / class_name.upper()
            folder.mkdir(parents=True, exist_ok=True)
            idx = [i for i, l in enumerate(labels) if l == class_id]
            # safety net: never ask for more images than the split actually has
            want = min(n_per_class, len(idx))
            if want < n_per_class:
                print(f"[CIFAKE] WARNING: {split}/{class_name.upper()} has only {len(idx)} "
                      f"images, wanted {n_per_class} -> using {want}")
            chosen = random.sample(idx, want)            # random but reproducible (fixed seed)
            t0 = time.time()
            for k, i in enumerate(chosen):
                part[i]["image"].convert("RGB").save(folder / f"{class_name.lower()}_{k:05d}.png")
                if (k + 1) % 5000 == 0:                  # progress, because this part is slow
                    print(f"[CIFAKE] {split}/{class_name.upper()}: {k + 1}/{want} saved "
                          f"({time.time() - t0:.0f} s)")
            print(f"[CIFAKE] {split}/{class_name.upper()}: saved {want} images "
                  f"in {time.time() - t0:.0f} s")


# ============================================================ B) Tiny-GenImage
def collect_from_split(split, gen_names, target, count, out_root):
    """Stream one split and save only images we still need.

    Returns True if every target is now full (so we can stop), False if the split
    ran out first.
    """
    print(f"[GenImage] streaming the '{split}' split (no full download) ...")
    stream = load_dataset("TheKernel01/Tiny-GenImage", split=split, streaming=True)

    seen = 0
    for seen, row in enumerate(stream, start=1):
        name = gen_names[row["generator"]]
        if count[name] < target[name]:                 # skip anything we already have enough of
            img = to_32x32(row["image"])
            if name == "Real":
                img.save(out_root / "REAL" / f"real_{count[name]:04d}.png")
            else:
                img.save(out_root / "FAKE" / f"{name}_{count[name]:04d}.png")
            count[name] += 1

            if all(count[k] >= target[k] for k in target):
                print(f"  [{split}] everything full after {seen} rows -> stopping early")
                return True

        # print even while we are only skipping, so it never looks stuck
        if seen % 2000 == 0:
            print(f"  [{split}] looked at {seen} rows | have {sum(count.values())}: {dict(count)}")

    print(f"  [{split}] split ended after {seen} rows | have: {dict(count)}")
    return False


def download_genimage():
    out_root = Path(config.GENIMAGE_DIR)
    if out_root.exists():
        print(f"[GenImage] '{out_root}' already exists -> skipping (delete it to rebuild)")
        return
    (out_root / "REAL").mkdir(parents=True)
    (out_root / "FAKE").mkdir(parents=True)

    # The generator names come from the dataset itself, so the label numbers always
    # line up. GENIMAGE_GENERATORS is only a fallback.
    probe = load_dataset("TheKernel01/Tiny-GenImage", split="validation", streaming=True)
    try:
        gen_names = probe.features["generator"].names
    except Exception:
        gen_names = GENIMAGE_GENERATORS
    fake_names = [g for g in gen_names if g != "Real"]
    print("[GenImage] generators in this dataset:", fake_names)

    n = config.GENIMAGE_PER_GENERATOR
    target = {g: n for g in fake_names}
    # Collect reals up to the most fakes we could possibly get. We trim the surplus at
    # the end so REAL exactly equals the FAKE total.
    target["Real"] = n * len(fake_names)
    count = Counter()

    # Read "validation" first. If something is still missing, carry on into "train".
    # Using GenImage's TRAIN split as test data is fine: we never train on GenImage.
    # Both models are trained on CIFAKE only, so every GenImage image is unseen data
    # either way, no matter which split it came from.
    for split in ["validation", "train"]:
        if collect_from_split(split, gen_names, target, count, out_root):
            break
        missing = {k: target[k] - count[k] for k in target if count[k] < target[k]}
        if not missing:
            break
        if split == "validation":
            print("[GenImage] still short after 'validation':", missing)
            print("[GenImage] carrying on into the 'train' split to fill only these gaps.")

    # ---- make the set exactly 50/50 ----
    fake_total = sum(count[g] for g in fake_names)
    reals = sorted((out_root / "REAL").glob("*.png"))
    for extra in reals[fake_total:]:                   # delete reals we do not need
        extra.unlink()
    real_total = min(len(reals), fake_total)

    # ---- report ----
    print("\n[GenImage] final count per generator:")
    for g in fake_names:
        short = "" if count[g] >= n else f"   <-- {n - count[g]} short"
        print(f"  {g:12s} {count[g]:5d}{short}")

    empty = [g for g in fake_names if count[g] == 0]
    if empty:
        print(f"\n[GenImage] NOTE: {', '.join(empty)} is not present in EITHER split of "
              f"Tiny-GenImage,\n           so the test set has {len(fake_names) - len(empty)} "
              f"generators, not {len(fake_names)}. This is a dataset limit, not an error.")

    print(f"\n[GenImage] FAKE total: {fake_total}")
    print(f"[GenImage] REAL total: {real_total}")
    if real_total == fake_total:
        print("[GenImage] balanced 50/50 ->", fake_total + real_total, "images")
    else:
        print(f"[GenImage] WARNING: not 50/50 -- only {real_total} reals were available "
              f"for {fake_total} fakes")


if __name__ == "__main__":
    download_cifake()
    download_genimage()
    print("\nDone. Folders ready:")
    print("  ", Path(config.CIFAKE_DIR).resolve())
    print("  ", Path(config.GENIMAGE_DIR).resolve())
