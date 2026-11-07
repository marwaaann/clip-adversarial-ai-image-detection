"""
PHASE 5 -- Table E2: the JPEG defence, re-measured on the FINAL classifier.

Table E measured JPEG q75 as a defence on the original classifier, CLIP ViT-B/32 +
logistic regression. Phase 3 replaced that with the MLP head, and attacks are
classifier-specific, so Table E no longer describes the system the project ships.
This reruns Step 7's procedure unchanged -- same JPEG function, same quality, same
2,000 images -- on the MLP-head classifier and on the FGSM/PGD images generated
against it in Phase 4a. Table E is kept as it was.

Output: results/table_e2_jpeg_defense_mlp.csv

Run:  python phase5_e2_jpeg_defense.py   (needs phase4_a_detector_v1.py, for the attacked images)
"""
import time
from pathlib import Path

import pandas as pd
import torch

import config
import phase4_common as p4
from models import accuracy
from step7_jpeg_defense import JPEG_QUALITY
from step5_attack_detector import jpeg_resave


def main():
    data = torch.load(p4.ADV_FILE)        # attacked against the MLP head, Phase 4a
    labels = data["labels"]
    model = p4.load_mlp_classifier()
    eps_list = [round(e * 255) for e in config.EPSILONS]
    print(f"JPEG quality {JPEG_QUALITY} | {len(labels)} images per set\n")

    keys = ["clean"] + [f"{att}_{e}" for att in ["FGSM", "PGD"] for e in eps_list]
    rows = []
    for key in keys:
        images = data[key]
        t0 = time.time()
        plain = accuracy(model, images, labels)
        jpeg = accuracy(model, jpeg_resave(images, quality=JPEG_QUALITY), labels)
        nice = "Clean" if key == "clean" else key.replace("_", " ") + "/255"
        rows.append({"Images": nice,
                     "No defence %": round(plain, 2),
                     f"JPEG q{JPEG_QUALITY} %": round(jpeg, 2),
                     "Change (pp)": round(jpeg - plain, 2)})
        print(f"  {nice:16s} {plain:6.2f}% -> {jpeg:6.2f}%   "
              f"({jpeg - plain:+6.2f} pp, {time.time() - t0:.0f} s)")

    table = pd.DataFrame(rows)
    print(f"\nTABLE E2 -- JPEG q{JPEG_QUALITY} as a defence, final classifier "
          f"(CLIP B/32 + MLP head), {len(labels)} images\n")
    print(table.to_string(index=False))

    clean = table[table["Images"] == "Clean"].iloc[0]
    print(f"\nCOST ON CLEAN IMAGES: {clean['No defence %']:.2f}% -> "
          f"{clean[f'JPEG q{JPEG_QUALITY} %']:.2f}%  ({clean['Change (pp)']:+.2f} pp)")
    print("As with Table E, this is an oblivious-attacker baseline; Table F2 attacks "
          "through the JPEG step.")

    out = Path(config.RESULTS_DIR) / "table_e2_jpeg_defense_mlp.csv"
    table.to_csv(out, index=False)
    print("\nSaved ->", out)


if __name__ == "__main__":
    main()
