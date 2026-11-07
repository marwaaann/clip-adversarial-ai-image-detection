"""
PHASE 4a -- Rebuild detector v1 around the new classifier.

The detector's four features are hf_ratio, confidence, entropy and jpeg_change.
Only the first is a property of the image alone; the other three are read off
the classifier's output. Phase 3 replaced the classifier, so the old detector's
coefficients were fitted to numbers that no longer exist and Table C does not
carry over. This script rebuilds it, changing nothing else:

  * the same four features, computed by step5_attack_detector.extract_features
  * the same half-and-half split of Step 4's 2,000 images, same seed
  * the same training signal: clean (0) vs FGSM at all three epsilons (1).
    PGD is never trained on, so PGD stays a genuinely unseen attack.
  * the same StandardScaler + balanced LogisticRegression, same 0.5 threshold

What is new is the attacked images themselves. Attacks are specific to the model
they are computed against, so FGSM and PGD are regenerated here against the MLP
head; Step 4's clip_adv_images.pt holds the old probe's adversarial images and is
used only for its clean tensor.

The false-positive rate is reported on all 20,000 clean test images rather than
on the 1,000 of Table C, broken down by class and with the detector's own 1,000
training images excluded, following check_detector_fpr.py.

Outputs:
    results/table_k_detector_v1_mlp.csv     detection, AUROC, FPR per attack
    results/table_k_fpr_clean.csv           the false-alarm breakdown
    results/table_k_weights.csv             what the detector relies on
    results/phase4/detector_v1_mlp.joblib   the fitted detector
    results/phase4/mlp_adv_images.pt        the regenerated attacks (resumable)

Run:  python phase4_a_detector_v1.py        (about 20 min, measured)
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import phase4_common as p4
from check_detector_fpr import held_out_mask
from models import DEVICE
from step5_attack_detector import FEATURE_NAMES, extract_features

THRESHOLD = 0.5


@torch.no_grad()
def accuracy(model, images, labels):
    correct = 0
    for i in range(0, len(images), config.BATCH_SIZE):
        x = images[i:i + config.BATCH_SIZE].to(DEVICE)
        y = labels[i:i + config.BATCH_SIZE].to(DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
    return 100 * correct / len(images)


def extract_chunked(model, images, chunk=2000):
    """extract_features over a big tensor, in pieces, so 20,000 images fit in memory."""
    parts = []
    for i in range(0, len(images), chunk):
        parts.append(extract_features(model, images[i:i + chunk]))
        print(f"    {min(i + chunk, len(images))}/{len(images)}")
    return np.concatenate(parts)


def main():
    t_start = time.time()
    res = Path(config.RESULTS_DIR)
    eps_list = [round(e * 255) for e in config.EPSILONS]
    keys = p4.attack_keys()

    print("Loading the Phase 3 classifier: CLIP B/32 (frozen) + MLP head ...")
    model = p4.load_mlp_classifier()
    images, labels = p4.clean_subset()
    print(f"  clean accuracy on the 2,000-image subset: {accuracy(model, images, labels):.2f}%")

    print("")
    print("Generating attacks against THIS classifier (checkpointed after each):")
    store = p4.generate_adv(model, images, labels)
    print("")
    print("  classifier accuracy under each attack:")
    for k in keys:
        print(f"    {k:9s} {accuracy(model, store[k], labels):6.2f}%")

    print("")
    print("Computing the 4 detector features:")
    feats = p4.cached_features(extract_features, model,
                               {k: store[k] for k in ["clean"] + keys},
                               p4.PHASE4 / "features_v1.npz")

    print("")
    print("Computing the same features for all 20,000 clean test images (strict FPR):")
    big_file = p4.PHASE4 / "features_v1_clean20k.npz"
    if big_file.exists():
        d = np.load(big_file)
        X20, y20 = d["X"], d["y"]
        print("  already cached")
    else:
        xs, ys = p4.clean_test_20k()
        X20, y20 = extract_chunked(model, xs), ys.numpy()
        np.savez(big_file, X=X20, y=y20)
        del xs
    print(f"  {len(X20)} images, per-class counts {np.bincount(y20)}")

    # ---------------- train, exactly as Step 5 did ----------------
    tr, te = p4.detector_split(len(images))
    X_train = np.concatenate([feats["clean"][tr]] + [feats[f"FGSM_{e}"][tr] for e in eps_list])
    y_train = np.concatenate([np.zeros(len(tr))] + [np.ones(len(tr))] * len(eps_list))
    detector = make_pipeline(StandardScaler(),
                             LogisticRegression(class_weight="balanced", max_iter=5000))
    detector.fit(X_train, y_train)
    joblib.dump(detector, p4.PHASE4 / "detector_v1_mlp.joblib")
    print("")
    print(f"Trained on {len(tr)} clean + {len(tr) * len(eps_list)} FGSM images (no PGD).")
    print("  saved ->", p4.PHASE4 / "detector_v1_mlp.joblib")

    # ---------------- false alarms on clean images ----------------
    s20 = detector.predict_proba(X20)[:, 1]
    flagged20 = s20 > THRESHOLD
    kept, n_train_imgs = held_out_mask(len(X20))
    masks = [("ALL 20,000", np.ones(len(X20), bool)),
             ("FAKE only", y20 == 0),
             ("REAL only", y20 == 1),
             ("ALL, held-out only", kept),
             ("FAKE, held-out only", (y20 == 0) & kept),
             ("REAL, held-out only", (y20 == 1) & kept)]
    fpr_rows = [{"Subset": name, "n": int(m.sum()),
                 "Flagged as attacked": int(flagged20[m].sum()),
                 "False-positive rate %": round(float(flagged20[m].mean() * 100), 2)}
                for name, m in masks]
    fpr_table = pd.DataFrame(fpr_rows)
    fpr_all = fpr_rows[0]["False-positive rate %"]
    fpr_held = fpr_rows[3]["False-positive rate %"]

    # the 1,000-image figure too, so the comparison with Table C is like-for-like
    clean_te = detector.predict_proba(feats["clean"][te])[:, 1]
    fpr_1000 = round(float(np.mean(clean_te > THRESHOLD) * 100), 2)

    # ---------------- detection on each attack ----------------
    s20_held = s20[kept]
    rows = []
    for att in ["FGSM", "PGD"]:
        for e in eps_list:
            adv = detector.predict_proba(feats[f"{att}_{e}"][te])[:, 1]
            auroc_small = roc_auc_score(np.r_[np.zeros(len(clean_te)), np.ones(len(adv))],
                                        np.r_[clean_te, adv])
            auroc_big = roc_auc_score(np.r_[np.zeros(len(s20_held)), np.ones(len(adv))],
                                      np.r_[s20_held, adv])
            rows.append({
                "Test attack": f"{att} {e}/255",
                "Seen in training?": "yes" if att == "FGSM" else "NO (unseen)",
                "Detection rate %": round(float(np.mean(adv > THRESHOLD) * 100), 2),
                "AUROC vs 1,000 clean": round(float(auroc_small), 3),
                "AUROC vs 19,000 clean": round(float(auroc_big), 3),
                "FPR on 20,000 clean %": fpr_all,
            })
    table = pd.DataFrame(rows)

    weights = pd.DataFrame(
        sorted(zip(FEATURE_NAMES, detector[-1].coef_[0]), key=lambda t: -abs(t[1])),
        columns=["Feature", "Weight"]).round(3)

    print("")
    print("TABLE K -- detector v1 on the new classifier (trained on clean vs FGSM only)")
    print(table.to_string(index=False))
    print("")
    print("FALSE ALARMS ON CLEAN IMAGES")
    print(fpr_table.to_string(index=False))
    print("")
    print(f"  on the 1,000 held-out subset images (Table C's measure): {fpr_1000}%")
    print(f"  detector trained on {n_train_imgs} of the 20,000; excluding them: {fpr_held}%")
    print("")
    print("WHAT THE DETECTOR RELIES ON (bigger absolute weight = more important)")
    print(weights.to_string(index=False))

    table.to_csv(res / "table_k_detector_v1_mlp.csv", index=False)
    fpr_table.to_csv(res / "table_k_fpr_clean.csv", index=False)
    weights.to_csv(res / "table_k_weights.csv", index=False)
    print("")
    print("Saved -> table_k_detector_v1_mlp.csv, table_k_fpr_clean.csv, table_k_weights.csv")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
