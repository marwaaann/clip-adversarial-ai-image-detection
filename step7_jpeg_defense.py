"""
STEP 7 -- Does a simple JPEG re-save DEFEND the CLIP detector?

Step 5 used "does the prediction move after a JPEG re-save?" as a way to SPOT an
attacked image. That worked because adversarial noise is fragile. This step asks the
obvious follow-up: if JPEG damages the noise, can we just JPEG every image before
classifying it, and get the right answer back?

  without defence:  image            -> CLIP detector -> prediction
  with defence:     image -> JPEG 75 -> CLIP detector -> prediction

This is an "input transformation" defence. It needs no retraining and no extra model.
We measure it on the same 2,000 images Step 4 attacked.

Important: a defence is only useful if it is cheap on CLEAN images too. A defence that
rescues attacked images but ruins normal ones is no good, so we report that cost.

Output: results/table_e_jpeg_defense.csv

Run:  python step7_jpeg_defense.py   (needs Step 4's clip_adv_images.pt)
"""
import time
from pathlib import Path

import pandas as pd
import torch

import config
from models import DEVICE, accuracy, load_clip_detector
# Reuse Step 5's exact JPEG function, so "JPEG" means the same thing in both steps.
from step5_attack_detector import jpeg_resave

JPEG_QUALITY = 75


def main():
    adv_file = Path(config.RESULTS_DIR) / "clip_adv_images.pt"
    if not adv_file.exists():
        raise SystemExit(f"{adv_file} not found -- run step4_attacks.py first.")

    data = torch.load(adv_file)
    labels = data["labels"]
    model = load_clip_detector()
    eps_list = [round(e * 255) for e in config.EPSILONS]

    print("Device:", DEVICE, "| JPEG quality:", JPEG_QUALITY)
    print(f"Images per set: {len(labels)}\n")

    keys = ["clean"] + [f"{att}_{e}" for att in ["FGSM", "PGD"] for e in eps_list]
    rows = []
    for key in keys:
        images = data[key]
        t0 = time.time()
        plain = accuracy(model, images, labels)                       # no defence
        jpeg = accuracy(model, jpeg_resave(images, quality=JPEG_QUALITY), labels)
        nice = "Clean" if key == "clean" else key.replace("_", " ") + "/255"
        rows.append({"Images": nice,
                     "No defence %": round(plain, 2),
                     f"JPEG q{JPEG_QUALITY} %": round(jpeg, 2),
                     "Change (pp)": round(jpeg - plain, 2)})
        print(f"  {nice:16s} {plain:6.2f}% -> {jpeg:6.2f}%   "
              f"({jpeg - plain:+6.2f} pp, {time.time() - t0:.0f} s)")

    table = pd.DataFrame(rows)
    print(f"\nTABLE E -- JPEG q{JPEG_QUALITY} as a defence, CLIP detector, "
          f"{len(labels)} images\n")
    print(table.to_string(index=False))

    # ---- the cost on clean images ----
    clean_row = table[table["Images"] == "Clean"].iloc[0]
    cost = clean_row["No defence %"] - clean_row[f"JPEG q{JPEG_QUALITY} %"]
    print(f"\nCOST ON CLEAN IMAGES: {clean_row['No defence %']:.2f}% -> "
          f"{clean_row[f'JPEG q{JPEG_QUALITY} %']:.2f}%  "
          f"({'loses' if cost > 0 else 'gains'} {abs(cost):.2f} pp)")

    # ---- how much is recovered on attacked images ----
    att = table[table["Images"] != "Clean"]
    print(f"\nRECOVERY ON ATTACKED IMAGES: "
          f"best {att['Change (pp)'].max():+.2f} pp, "
          f"worst {att['Change (pp)'].min():+.2f} pp, "
          f"average {att['Change (pp)'].mean():+.2f} pp")

    out = Path(config.RESULTS_DIR) / "table_e_jpeg_defense.csv"
    table.to_csv(out, index=False)
    print("\nSaved ->", out)

    # ---- the honest caveat ----
    print("\n" + "-" * 78)
    print("HONEST LIMITATION -- this is NOT a solved defence.")
    print("These numbers assume the attacker does not know about the JPEG step. That is")
    print("the weakest possible threat model. Athalye et al. (2018), 'Obfuscated")
    print("Gradients Give a False Sense of Security', broke 7 of 9 defences accepted at")
    print("ICLR 2018, most of them input transformations like this one. JPEG is not")
    print("differentiable, so it blocks the normal gradient; their BPDA attack simply")
    print("replaces the JPEG step with the identity function on the backward pass and")
    print("attacks straight through it. An attacker can also optimise the perturbation")
    print("to SURVIVE compression (Expectation over Transformation). Report Table E as")
    print("an oblivious-attacker baseline, not as a defence.")
    print("-" * 78)


if __name__ == "__main__":
    main()
