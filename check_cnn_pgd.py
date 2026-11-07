"""
CHECK -- is Table B's CNN PGD row trustworthy, or was the 10-step attack too weak?

A weak attack makes a model look more robust than it really is. Table B used PGD with
10 steps and 1 random start. Here we attack the SAME 2,000 images with a much stronger
PGD: 50 steps and 5 random restarts.

"5 random restarts" = run the whole attack 5 times, each starting from a different
random point inside the epsilon ball. An image counts as BROKEN if ANY of the 5
restarts fools the model. That is the worst case for the model, so the accuracy it
reports is the lowest (most honest) one.

This touches nothing else: it only reads results/attack_subset_idx.npy so it hits
exactly the same images Step 4 used.

Run:  python check_cnn_pgd.py     (CNN only, so it is fast -- a few minutes)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchattacks
from torch.utils.data import Subset

import config
from models import DEVICE, accuracy, load_cnn, load_split, make_loader

STRONG_STEPS = 50
RESTARTS = 5
# Table B's CNN PGD row, so we can compare like with like
TABLE_B_PGD = {2: 51.70, 4: 12.25, 8: 0.70}


def load_same_subset():
    """Load the exact 2,000 images Step 4 attacked, using the indices it saved."""
    idx_file = Path(config.RESULTS_DIR) / "attack_subset_idx.npy"
    if not idx_file.exists():
        raise SystemExit(f"{idx_file} not found -- run step4_attacks.py first.")
    idx = np.load(idx_file)

    test_ds = load_split("test")
    xs, ys = [], []
    for x, y in make_loader(Subset(test_ds, idx.tolist())):
        xs.append(x)
        ys.append(y)
    images, labels = torch.cat(xs), torch.cat(ys)
    print(f"Loaded the same {len(images)} images from {idx_file.name} "
          f"| FAKE: {int((labels == 0).sum())} REAL: {int((labels == 1).sum())}")
    return images, labels


@torch.no_grad()
def wrong_mask(model, images, labels):
    """True where the model gets the image WRONG."""
    out = []
    for i in range(0, len(images), config.BATCH_SIZE):
        x = images[i:i + config.BATCH_SIZE].to(DEVICE)
        y = labels[i:i + config.BATCH_SIZE].to(DEVICE)
        out.append((model(x).argmax(1) != y).cpu())
    return torch.cat(out)


def strong_pgd_accuracy(model, images, labels, eps, label):
    """PGD with STRONG_STEPS steps, repeated RESTARTS times.

    An image is broken if ANY restart breaks it, so `broken` only ever grows.
    """
    broken = torch.zeros(len(images), dtype=torch.bool)
    per_restart = []

    for r in range(1, RESTARTS + 1):
        attack = torchattacks.PGD(model, eps=eps, alpha=eps / 4,
                                  steps=STRONG_STEPS, random_start=True)
        adv = []
        n_batches = (len(images) + config.BATCH_SIZE - 1) // config.BATCH_SIZE
        t0 = time.time()
        for b, i in enumerate(range(0, len(images), config.BATCH_SIZE), start=1):
            x = images[i:i + config.BATCH_SIZE].to(DEVICE)
            y = labels[i:i + config.BATCH_SIZE].to(DEVICE)
            adv.append(attack(x, y).detach().cpu())
            print(f"\r    {label} restart {r}/{RESTARTS} batch {b}/{n_batches} "
                  f"| {time.time() - t0:3.0f} s ", end="", flush=True)
        adv = torch.cat(adv)

        this_restart = wrong_mask(model, adv, labels)
        broken |= this_restart                       # accumulate the worst case
        per_restart.append(100 * (1 - this_restart.float().mean().item()))
        print(f"\r    {label} restart {r}/{RESTARTS}: this restart alone "
              f"{per_restart[-1]:6.2f}%  | cumulative worst-case "
              f"{100 * (1 - broken.float().mean().item()):6.2f}%        ")

    return 100 * (1 - broken.float().mean().item()), per_restart


def main():
    torch.manual_seed(config.SEED)
    print("Device:", DEVICE, "| batch size:", config.BATCH_SIZE)
    print(f"Strong PGD: {STRONG_STEPS} steps, {RESTARTS} random restarts, alpha = eps/4 "
          f"(same alpha as Step 4, so only steps and restarts change)\n")

    images, labels = load_same_subset()
    cnn = load_cnn()

    clean = accuracy(cnn, images, labels)
    print(f"CNN clean accuracy: {clean:.2f}%   (Step 4 reported 94.60%)\n")

    rows = []
    for eps in config.EPSILONS:
        e = round(eps * 255)
        print(f"=== eps {e}/255 ===")
        strong, per_restart = strong_pgd_accuracy(cnn, images, labels, eps, f"PGD {e}/255")
        weak = TABLE_B_PGD[e]
        rows.append({
            "eps": f"{e}/255",
            "PGD 10 steps, 1 start (Table B) %": weak,
            f"PGD {STRONG_STEPS} steps, {RESTARTS} restarts %": round(strong, 2),
            "drop (pp)": round(weak - strong, 2),
            "best single restart %": round(min(per_restart), 2),
        })
        print(f"  -> Table B said {weak:.2f}%, strong PGD says {strong:.2f}% "
              f"(drop {weak - strong:+.2f} pp)\n")

    table = pd.DataFrame(rows)
    print("COMPARISON -- CNN under PGD\n")
    print(table.to_string(index=False))

    worst_drop = table["drop (pp)"].max()
    print(f"\nLargest drop: {worst_drop:.2f} percentage points")

    if worst_drop > 3.0:
        out = Path(config.RESULTS_DIR) / "table_b_cnn_strong_pgd.csv"
        table.to_csv(out, index=False)
        print("\nVERDICT: the 10-step PGD in Table B was TOO WEAK.")
        print("         The CNN is less robust than Table B suggests -- use these numbers,")
        print("         or report both and say which attack produced which.")
        print("Saved ->", out)
    else:
        print("\nVERDICT: Table B's CNN PGD row is TRUSTWORTHY.")
        print("         A 5x longer attack with 5 restarts changes it by at most "
              f"{worst_drop:.2f} pp,")
        print("         so 10-step PGD had already essentially converged.")
        print("         (No CSV written -- there is nothing to correct.)")


if __name__ == "__main__":
    main()
