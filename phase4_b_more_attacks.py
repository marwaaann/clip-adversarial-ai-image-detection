"""
PHASE 4b -- Four attacks the detector has never seen.

Table K showed the detector generalising from FGSM to PGD. That is one unseen
attack, and PGD is FGSM's close relative: both are gradient ascent on the same
loss. This script asks the harder question with four attacks that differ from
the training signal in different ways:

  BIM       iterated FGSM without the random start. Closest to what it knows.
  MI-FGSM   adds momentum, which changes the direction the perturbation takes.
  APGD-CE   adapts its own step size and restarts from the best point found;
            a genuinely better optimiser, run here at 10 steps so it shares
            eps and step count with PGD, BIM and MI-FGSM. Any difference in
            detection is then down to the algorithm, not the budget.
  Square    black-box random search. It never sees a gradient, so its
            perturbations are sparse coloured patches rather than the smooth
            noise every other attack produces. This is the real test.

Only the 1,000 held-out images are attacked. The detector trained on the other
1,000, and nothing here is ever trained on, so attacking all 2,000 and throwing
half away would double the runtime for no extra information.

AN HONEST MEASURE. A detection rate over all attacked images is misleading when
an attack often fails: an image the attack never managed to flip is barely
perturbed, so failing to flag it is not really a miss. Square in particular
fails on many images at a small query budget. Table L therefore reports both the
rate over everything and the rate over SUCCESSFUL adversarial examples only --
images the classifier got right before the attack and wrong after.

Outputs:
    results/table_l_unseen_attacks.csv      Table L
    results/phase4/mlp_adv_4b.pt            the attacked images (resumable)
    results/phase4/features_4b.npz          their detector features

Run:  python phase4_b_more_attacks.py       (about 70 min, measured)
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torchattacks
from sklearn.metrics import roc_auc_score

import config
import phase4_common as p4
from improve_f_attacks import attack_in_batches
from models import DEVICE
from step5_attack_detector import extract_features

THRESHOLD = 0.5
SQUARE_QUERIES = 500
SQUARE_BATCH = 64          # Square is forward-only, so a bigger batch is free
ADV_4B = p4.PHASE4 / "mlp_adv_4b.pt"

# name -> (builder, batch size). Order is the order they run in.
ATTACKS = [
    ("BIM", lambda m, e: torchattacks.BIM(
        m, eps=e, alpha=e / 4, steps=config.PGD_STEPS), config.BATCH_SIZE),
    ("MI-FGSM", lambda m, e: torchattacks.MIFGSM(
        m, eps=e, alpha=e / 4, steps=config.PGD_STEPS, decay=1.0), config.BATCH_SIZE),
    ("APGD-CE", lambda m, e: torchattacks.APGD(
        m, norm="Linf", eps=e, steps=10, n_restarts=1, loss="ce",
        seed=config.SEED), config.BATCH_SIZE),
    ("Square", lambda m, e: torchattacks.Square(
        m, norm="Linf", eps=e, n_queries=SQUARE_QUERIES, n_restarts=1,
        seed=config.SEED), SQUARE_BATCH),
]


@torch.no_grad()
def predict(model, images, bs=128):
    out = []
    for i in range(0, len(images), bs):
        out.append(model(images[i:i + bs].to(DEVICE)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def generate(model, images, labels):
    """Every attack at every epsilon, checkpointed to disk after each one."""
    store = torch.load(ADV_4B) if ADV_4B.exists() else {}
    for name, build, bs in ATTACKS:
        for eps in config.EPSILONS:
            e = round(eps * 255)
            key = f"{name}_{e}"
            if key in store:
                print(f"  {key:12s} already on disk, skipped")
                continue
            t0 = time.time()
            store[key] = attack_in_batches(build(model, eps), images, labels, bs=bs)
            torch.save(store, ADV_4B)
            print(f"  {key:12s} {(time.time() - t0) / 60:5.1f} min, checkpointed")
    return store


def main():
    t_start = time.time()
    res = Path(config.RESULTS_DIR)
    eps_list = [round(e * 255) for e in config.EPSILONS]

    model = p4.load_mlp_classifier()
    all_images, all_labels = p4.clean_subset()
    tr, te = p4.detector_split(len(all_images))
    images, labels = all_images[te], all_labels[te]
    print(f"Attacking the {len(images)} held-out images (the detector trained on the other "
          f"{len(tr)}).")
    print(f"Square: {SQUARE_QUERIES} queries, batch {SQUARE_BATCH}. APGD-CE: 10 steps.")

    clean_pred = predict(model, images)
    was_right = clean_pred == labels.numpy()
    print(f"  clean accuracy on these {len(images)}: {100 * was_right.mean():.2f}%")

    print("")
    print("Generating attacks:")
    store = generate(model, images, labels)

    print("")
    print("Computing the 4 detector features:")
    feats = p4.cached_features(extract_features, model, store,
                               p4.PHASE4 / "features_4b.npz")

    detector = joblib.load(p4.PHASE4 / "detector_v1_mlp.joblib")

    # the clean reference for AUROC: the 19,000 test images the detector never trained on
    d = np.load(p4.PHASE4 / "features_v1_clean20k.npz")
    from check_detector_fpr import held_out_mask
    kept, _ = held_out_mask(len(d["X"]))
    clean_scores = detector.predict_proba(d["X"][kept])[:, 1]
    fpr = round(float(np.mean(clean_scores > THRESHOLD) * 100), 2)

    def row_for(name, e, seen, X, adv_images):
        """One Table L row: how well the attack worked, and how well it was caught."""
        ok = predict(model, adv_images) == labels.numpy()
        success = was_right & ~ok                       # right before, wrong after
        s = detector.predict_proba(X)[:, 1]
        flagged = s > THRESHOLD
        return {"Attack": name, "eps": f"{e}/255", "Seen in training?": seen,
                "Classifier acc %": round(float(100 * ok.mean()), 2),
                "Attack success %": round(float(100 * success.mean()), 2),
                "Detection rate %": round(float(flagged.mean() * 100), 2),
                "Detection on successful %": (round(float(flagged[success].mean() * 100), 2)
                                              if success.any() else None),
                "AUROC": round(float(roc_auc_score(
                    np.r_[np.zeros(len(clean_scores)), np.ones(len(s))],
                    np.r_[clean_scores, s])), 3),
                "FPR %": fpr}

    # Table K's own attacks, restricted to the same held-out images, as the baseline rows.
    # Their features and images live in the 2,000-image stores, so both are indexed by te.
    old_feats = dict(np.load(p4.PHASE4 / "features_v1.npz"))
    old_store = torch.load(p4.ADV_FILE)
    rows = [row_for(name, e, "yes" if name == "FGSM" else "NO (unseen)",
                    old_feats[f"{name}_{e}"][te], old_store[f"{name}_{e}"][te])
            for name in ["FGSM", "PGD"] for e in eps_list]
    del old_store

    rows += [row_for(name, e, "NO (unseen)", feats[f"{name}_{e}"], store[f"{name}_{e}"])
             for name, _, _ in ATTACKS for e in eps_list]

    table = pd.DataFrame(rows)
    print("")
    print("TABLE L -- detector v1 (trained on clean vs FGSM only) against unseen attacks")
    print(table.to_string(index=False))

    table.to_csv(res / "table_l_unseen_attacks.csv", index=False)
    print("")
    print("Saved ->", res / "table_l_unseen_attacks.csv")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
