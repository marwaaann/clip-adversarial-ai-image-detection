"""
STEP 4 -- Attack both models with FGSM and PGD.

FGSM (minor project): ONE big step in the direction that increases the loss.
PGD  (new):           10 small steps, each followed by "project back" so the
                      total change per pixel never exceeds epsilon.
                      PGD is much stronger than FGSM.

epsilon = max change per pixel, on the 0-1 scale:
    2/255, 4/255, 8/255  = 2, 4, 8 grey levels out of 255 (invisible to humans)

WHICH IMAGES: the test set now has 20,000 images, and PGD on CLIP needs 10
CLIP forward+backward passes per image, so attacking all of them would take
many hours. We therefore attack a FIXED, BALANCED sample of
config.ATTACK_SUBSET_SIZE images (half FAKE, half REAL). The choice uses
config.SEED, so it is the same sample every run, and the chosen positions are
written to results/attack_subset_idx.npy for the paper.

Both models are attacked:
  - old CNN (minor project)
  - new CLIP detector (Steps 2-3)
Plus a "transfer" test: attack images made on the CNN, shown to CLIP.

Output:
  results/table_b_attack_accuracy.csv   -> Table B for your paper
  results/attack_subset_idx.npy         -> which test images were attacked
  results/clip_adv_images.pt            -> attacked images, needed by Step 5

Run:  python step4_attacks.py
Time: CNN part is seconds. CLIP PGD is the slow part (every step = full CLIP
forward + backward). Expect a while on a GPU; much longer on CPU.
Attacks run in fp32 on purpose -- no autocast -- so gradients are exact.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchattacks
from torch.utils.data import Subset

import config
from models import DEVICE, accuracy, load_clip_detector, load_cnn, load_split, make_loader


def pick_attack_subset(dataset):
    """Pick a fixed, balanced sample: half FAKE, half REAL.

    Stratified = we take the same number from each class on purpose, instead of
    sampling at random and hoping the two classes come out even.
    """
    targets = np.array(dataset.targets)              # 0 = FAKE, 1 = REAL
    per_class = config.ATTACK_SUBSET_SIZE // 2
    rng = np.random.default_rng(config.SEED)         # fixed seed -> same images every run

    picks = []
    for class_id, class_name in enumerate(dataset.classes):
        pool = np.flatnonzero(targets == class_id)
        if len(pool) < per_class:
            raise SystemExit(f"Only {len(pool)} {class_name} test images, need {per_class}. "
                             f"Lower ATTACK_SUBSET_SIZE in config.py.")
        picks.append(rng.choice(pool, size=per_class, replace=False))
        print(f"  {class_name}: {per_class} of {len(pool)}")

    idx = np.sort(np.concatenate(picks))             # sorted = faster to read from disk

    out = Path(config.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    np.save(out / "attack_subset_idx.npy", idx)
    print("Saved ->", out / "attack_subset_idx.npy")
    return idx


def get_attack_images():
    """Loads ONLY the chosen test images into two tensors (images, labels)."""
    test_ds = load_split("test")
    print(f"Full test set: {len(test_ds)} images. Choosing {config.ATTACK_SUBSET_SIZE}:")
    idx = pick_attack_subset(test_ds)

    xs, ys = [], []
    for x, y in make_loader(Subset(test_ds, idx.tolist())):
        xs.append(x)
        ys.append(y)
    return torch.cat(xs), torch.cat(ys)


def run_attack(attack, images, labels, label):
    """Returns the attacked version of every image (kept on CPU)."""
    adv = []
    n_batches = (len(images) + config.BATCH_SIZE - 1) // config.BATCH_SIZE
    t0 = time.time()
    for b, i in enumerate(range(0, len(images), config.BATCH_SIZE), start=1):
        x = images[i:i + config.BATCH_SIZE].to(DEVICE)
        y = labels[i:i + config.BATCH_SIZE].to(DEVICE)
        adv.append(attack(x, y).detach().cpu())
        # progress on one line that keeps rewriting itself, so you can see it moving
        el = time.time() - t0
        print(f"\r    {label:12s} batch {b}/{n_batches} | {el:4.0f} s elapsed, "
              f"~{el / b * (n_batches - b):4.0f} s left ", end="", flush=True)
    print("\r" + " " * 70, end="\r")                 # clear the progress line
    return torch.cat(adv)


def main():
    torch.manual_seed(config.SEED)
    print("Device:", DEVICE, "| attack batch size:", config.BATCH_SIZE)
    images, labels = get_attack_images()
    print("Attacking:", tuple(images.shape),         # (2000, 3, 32, 32)
          "| FAKE:", int((labels == 0).sum()), "REAL:", int((labels == 1).sum()))

    models = {"CNN (minor)": load_cnn(), "CLIP + LogReg": load_clip_detector()}

    rows = []
    saved = {"clean": images, "labels": labels}   # for Step 5
    cnn_adv = {}                                  # for the transfer test

    for name, model in models.items():
        row = {"Model": name, "Clean": accuracy(model, images, labels)}
        print(f"\n=== {name} ===  clean accuracy {row['Clean']:.2f}%")

        for eps in config.EPSILONS:
            e = round(eps * 255)
            attacks = {
                "FGSM": torchattacks.FGSM(model, eps=eps),
                "PGD": torchattacks.PGD(model, eps=eps, alpha=eps / 4, steps=config.PGD_STEPS, random_start=True),
            }
            for att_name, attack in attacks.items():
                col = f"{att_name} {e}/255"
                t0 = time.time()
                adv = run_attack(attack, images, labels, col)
                acc = accuracy(model, adv, labels)
                row[col] = acc
                print(f"  {col:12s} accuracy {acc:6.2f}%   ({time.time() - t0:.0f} s)")

                if name.startswith("CLIP"):
                    saved[f"{att_name}_{e}"] = adv
                else:
                    cnn_adv[col] = adv
        rows.append(row)

    # transfer: attacks built on the CNN, shown to CLIP
    clip = models["CLIP + LogReg"]
    row = {"Model": "CLIP, attacks made on CNN (transfer)", "Clean": rows[1]["Clean"]}
    for col, adv in cnn_adv.items():
        row[col] = accuracy(clip, adv, labels)
    rows.append(row)

    table = pd.DataFrame(rows).set_index("Model").round(2)
    print(f"\nTABLE B -- accuracy (%) under attack, on {len(images)} test images\n")
    print(table.to_string())

    out = Path(config.RESULTS_DIR)
    table.to_csv(out / "table_b_attack_accuracy.csv")
    torch.save(saved, out / "clip_adv_images.pt")
    print("\nSaved ->", out / "table_b_attack_accuracy.csv")
    print("Saved ->", out / "clip_adv_images.pt")


if __name__ == "__main__":
    main()
