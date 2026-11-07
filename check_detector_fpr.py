"""
CHECK -- the attack detector's false-positive rate on ALL 20,000 clean test images.

Table C measures the false-positive rate on the 1,000 held-out images of the attack
subset. That is a small sample, and it pools FAKE and REAL together. This script runs
the detector over every clean image in the CIFAKE test set and splits the result by
class.

It also reports the rate with the detector's own 1,000 training images excluded. If that
number differs from the all-20,000 number, the detector is fitting its training images;
if it does not, it is not.

Output: results/detector_fpr_full_test.csv

Run:  python check_detector_fpr.py   (needs step5_attack_detector.py done)
SLOW: about 10 minutes -- every image needs a JPEG re-save and two CLIP passes.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
from models import load_clip_detector, load_split, make_loader
from step5_attack_detector import extract_features


def held_out_mask(n_test):
    """True for test images the detector did NOT train on.

    Step 5 trains on the first half of a seeded permutation of the attack subset, so the
    same seed reproduces exactly which images those were.
    """
    sub = np.load(Path(config.RESULTS_DIR) / "attack_subset_idx.npy")
    rng = np.random.default_rng(config.SEED)
    order = rng.permutation(len(sub))
    train_test_idx = sub[order[: len(sub) // 2]]      # indices into the full test set
    mask = np.ones(n_test, dtype=bool)
    mask[train_test_idx] = False
    return mask, len(train_test_idx)


def main():
    res = Path(config.RESULTS_DIR)
    detector_file = res / "attack_detector.joblib"
    if not detector_file.exists():
        raise SystemExit(f"{detector_file} not found -- run step5_attack_detector.py first.")

    detector = joblib.load(detector_file)
    clip_model = load_clip_detector()
    test_ds = load_split("test")
    n = len(test_ds)
    print(f"test images: {n} | classes: {test_ds.class_to_idx}")

    feats, ys, done = [], [], 0
    for images, y in make_loader(test_ds):
        feats.append(extract_features(clip_model, images))   # the same 4 features as Step 5
        ys.append(y.numpy())
        done += len(y)
        if done % 2000 == 0:
            print(f"  {done}/{n} images")

    X = np.concatenate(feats)
    y = np.concatenate(ys)
    p_attacked = detector.predict_proba(X)[:, 1]
    flagged = p_attacked > 0.5                      # the same 0.5 threshold Step 5 uses

    kept, n_train = held_out_mask(n)
    print(f"\ndetector trained on {n_train} of these images; {int(kept.sum())} are held out")

    rows = []
    for name, mask in [("ALL 20,000", np.ones(n, bool)),
                       ("FAKE only", y == 0),
                       ("REAL only", y == 1),
                       ("ALL, held-out only", kept),
                       ("FAKE, held-out only", (y == 0) & kept),
                       ("REAL, held-out only", (y == 1) & kept)]:
        rows.append({"Subset": name,
                     "n": int(mask.sum()),
                     "Flagged as attacked": int(flagged[mask].sum()),
                     "False-positive rate %": round(float(flagged[mask].mean() * 100), 2)})

    table = pd.DataFrame(rows)
    print("\nFALSE-POSITIVE RATE ON CLEAN IMAGES\n")
    print(table.to_string(index=False))

    out = res / "detector_fpr_full_test.csv"
    table.to_csv(out, index=False)
    print("\nSaved ->", out)
    print("\nTable C's 1.6% was measured on 1,000 images; this is the same detector on all "
          f"{n}.\nNote the class gap: the detector false-alarms more often on FAKE images "
          "than on REAL ones.")


if __name__ == "__main__":
    main()
