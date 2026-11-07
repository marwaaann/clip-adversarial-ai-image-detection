"""
PHASE 4c -- Detector v2: more features, and a test of one specific prediction.

Three detectors are compared on all 18 attack sets from Tables K and L:

  v1       logistic regression on the original 4 features
  v2-LR    logistic regression on 11 features
  v2-MLP   a small MLP (one hidden layer of 32) on the same 11

All three are trained on exactly the same signal as v1 was: clean (0) versus
FGSM at 2, 4 and 8 of 255 (1), on the same seeded half of Step 4's 2,000
images. PGD and the four Phase 4b attacks are never trained on. The MLP is
balanced by replicating the clean rows to match the FGSM count, which is what
class_weight="balanced" does for the logistic regressions.

THE PREDICTION UNDER TEST. Phase 4a found FGSM detection about 18 points below
the old detector's and offered an explanation, written into phase4_common.py
before this experiment ran: the MLP-head classifier is sharper than the old
linear probe, so its probabilities sit nearer 0 and 1, and jpeg_change -- the
shift in P(REAL) after a JPEG q75 re-save -- has less room to move. If that is
right, measuring the same shift on the logit margin instead, where saturation
cannot compress it, should separate clean from attacked better.

This script tests that three ways, and reports all three whichever way they
come out:
  1. single-feature AUROC of jpeg_change against jpeg_change_logit
  2. how saturated the probabilities actually are, and the median shift each
     feature sees on clean and on attacked images
  3. whether jpeg_change_logit earns weight once it is available

Nothing new is attacked. All 18 attack sets already exist on disk, so this is
forward-only feature extraction, checkpointed after every set and guarded by a
wall-clock budget so it cannot run away unattended.

Outputs:
    results/table_m_detector_v2.csv       v1 vs v2-LR vs v2-MLP on 18 attacks
    results/table_m_fpr.csv               false alarms on the clean test set
    results/table_m_importance.csv        feature importance, three ways
    results/table_m_saturation.csv        the saturation diagnostic
    results/phase4/features_v2*.npz       the cached features (resumable)

Run:  python phase4_c_detector_v2.py      (about 15 min, hard-capped at 3.5 h)
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import phase4_common as p4
from check_detector_fpr import held_out_mask
from models import DEVICE
from phase4_features_v2 import (FEATURE_NAMES_V2, V1_SLICE, extract_features_v2,
                                extract_features_v2_chunked)

THRESHOLD = 0.5
MAX_HOURS = 3.5                 # hard guard: save and stop rather than run away
BS = 128
V2_FILE = p4.PHASE4 / "features_v2.npz"
V2_CLEAN20K = p4.PHASE4 / "features_v2_clean20k.npz"
MASKS_FILE = p4.PHASE4 / "success_masks.npz"
ADV_4B = p4.PHASE4 / "mlp_adv_4b.pt"

ATTACKS_4B = ["BIM", "MI-FGSM", "APGD-CE", "Square"]


@torch.no_grad()
def predict(model, images, bs=256):
    out = []
    for i in range(0, len(images), bs):
        out.append(model(images[i:i + bs].to(DEVICE)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def gather_sets(model):
    """Every image set to featurise, plus the success mask for each attack set.

    The 2,000-image sets are sliced to the held-out half, so every set here is
    the same 1,000 images and the three detectors are compared on identical data.
    """
    eps_list = [round(e * 255) for e in config.EPSILONS]
    all_images, all_labels = p4.clean_subset()
    tr, te = p4.detector_split(len(all_images))
    y_te = all_labels[te].numpy()

    sets, masks = {}, {}
    was_right_te = predict(model, all_images[te]) == y_te

    # the training rows need the OTHER half, so keep both halves of clean and FGSM
    store = torch.load(p4.ADV_FILE)
    sets["clean_tr"] = all_images[tr]
    sets["clean"] = all_images[te]
    for name in ("FGSM", "PGD"):
        for e in eps_list:
            key = f"{name}_{e}"
            if name == "FGSM":
                sets[f"{key}_tr"] = store[key][tr]
            sets[key] = store[key][te]
            ok = predict(model, store[key][te]) == y_te
            masks[key] = was_right_te & ~ok
    del store

    store4b = torch.load(ADV_4B)
    for name in ATTACKS_4B:
        for e in eps_list:
            key = f"{name}_{e}"
            sets[key] = store4b[key]
            ok = predict(model, store4b[key]) == y_te
            masks[key] = was_right_te & ~ok
    del store4b

    return sets, masks, tr, te, all_labels


def featurise(model, sets, t_start):
    """v2 features for every set, cached per set, with a wall-clock guard."""
    have = dict(np.load(V2_FILE)) if V2_FILE.exists() else {}
    for name, imgs in sets.items():
        if name in have:
            print(f"  {name:14s} cached")
            continue
        if (time.time() - t_start) / 3600 > MAX_HOURS:
            np.savez(V2_FILE, **have)
            raise SystemExit(
                f"\nSTOPPED at the {MAX_HOURS}h guard with {len(have)}/{len(sets)} sets done.\n"
                f"Everything finished is saved in {V2_FILE}; re-running resumes from there.")
        t0 = time.time()
        have[name] = extract_features_v2(model, imgs, bs=BS, label=name)
        np.savez(V2_FILE, **have)
        print(f"  {name:14s} {len(imgs)} images in {time.time() - t0:.0f}s, checkpointed",
              flush=True)
    return {k: have[k] for k in sets}


N_ALL = len(FEATURE_NAMES_V2)
# name -> (which feature columns, which model). "v1+logit" is the ablation that
# isolates jpeg_change_logit: if the saturation explanation is the reason FGSM
# detection fell, then v1 plus that one feature should recover it, without any
# help from the embedding-cosine features.
SPECS = [
    ("v1", list(range(4)), "lr"),
    ("v1+logit", list(range(5)), "lr"),
    ("v2-LR", list(range(N_ALL)), "lr"),
    ("v2-MLP", list(range(N_ALL)), "mlp"),
]


def fit_detectors(X_tr_v2, y_tr):
    """Every detector in SPECS, all on the same clean-vs-FGSM training signal."""
    # MLPClassifier has no class_weight, so balance by replicating the minority rows
    n_pos, n_neg = int((y_tr == 1).sum()), int((y_tr == 0).sum())
    reps = max(1, round(n_pos / n_neg))
    bal = np.concatenate([np.flatnonzero(y_tr == 1)]
                         + [np.flatnonzero(y_tr == 0)] * reps)

    dets = {}
    for name, cols, kind in SPECS:
        if kind == "lr":
            pipe = make_pipeline(
                StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=5000))
            pipe.fit(X_tr_v2[:, cols], y_tr)
        else:
            pipe = make_pipeline(
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=3000,
                              early_stopping=True, validation_fraction=0.15,
                              random_state=config.SEED))
            pipe.fit(X_tr_v2[bal][:, cols], y_tr[bal])
            print(f"  {name} trained on {len(bal)} rows "
                  f"({n_pos} FGSM, {n_neg} clean replicated {reps}x)")
        dets[name] = (pipe, cols)
    return dets


def main():
    t_start = time.time()
    res = Path(config.RESULTS_DIR)
    eps_list = [round(e * 255) for e in config.EPSILONS]

    print("Loading the classifier and collecting the 18 attack sets ...")
    model = p4.load_mlp_classifier()
    sets, masks, tr, te, all_labels = gather_sets(model)
    np.savez(MASKS_FILE, **{k: v for k, v in masks.items()})
    print(f"  {len(sets)} image sets, {len(masks)} of them attacks")

    print("")
    print(f"Extracting the 11 v2 features (hard cap {MAX_HOURS}h, checkpointed per set):")
    feats = featurise(model, sets, t_start)

    print("")
    print("Extracting them for all 20,000 clean test images (for the FPR):")
    if V2_CLEAN20K.exists():
        d = np.load(V2_CLEAN20K)
        X20, y20 = d["X"], d["y"]
        print("  cached")
    else:
        xs, ys = p4.clean_test_20k()
        X20, y20 = extract_features_v2_chunked(model, xs, bs=BS, label="clean20k"), ys.numpy()
        np.savez(V2_CLEAN20K, X=X20, y=y20)
        del xs

    # ---------------- sanity: the v1 slice must reproduce Phase 4a ----------------
    old_v1 = dict(np.load(p4.PHASE4 / "features_v1.npz"))
    d_v1 = np.abs(feats["clean"][:, V1_SLICE] - old_v1["clean"][te]).max()
    print(f"  v1 slice vs Phase 4a's cached features: max difference {d_v1:.2e}")
    assert d_v1 < 1e-4, "v2's first four columns do not reproduce v1"

    # ---------------- train ----------------
    print("")
    print("Training the three detectors on clean vs FGSM only ...")
    fgsm_tr = [feats[f"FGSM_{e}_tr"] for e in eps_list]
    X_tr = np.concatenate([feats["clean_tr"]] + fgsm_tr)
    y_tr = np.concatenate([np.zeros(len(feats["clean_tr"]))]
                          + [np.ones(len(a)) for a in fgsm_tr])
    dets = fit_detectors(X_tr, y_tr)
    for name, (pipe, cols) in dets.items():
        joblib.dump({"pipeline": pipe, "columns": cols,
                     "feature_names": [FEATURE_NAMES_V2[c] for c in cols]},
                    p4.PHASE4 / f"detector_{name}.joblib")

    def score(name, X):
        pipe, cols = dets[name]
        return pipe.predict_proba(X[:, cols])[:, 1]

    # clean reference: the 19,000 test images no detector trained on
    kept, n_train_imgs = held_out_mask(len(X20))
    clean_ref = {n: score(n, X20[kept]) for n in dets}

    fpr_rows = []
    for n in dets:
        s_all = score(n, X20)
        fpr_rows.append({
            "Detector": n, "Features": len(dets[n][1]),
            "FPR on 20,000 clean %": round(float(np.mean(s_all > THRESHOLD) * 100), 2),
            "FPR on 19,000 held-out %": round(float(np.mean(clean_ref[n] > THRESHOLD) * 100), 2),
            "FPR on FAKE %": round(float(np.mean(s_all[y20 == 0] > THRESHOLD) * 100), 2),
            "FPR on REAL %": round(float(np.mean(s_all[y20 == 1] > THRESHOLD) * 100), 2)})
    fpr_table = pd.DataFrame(fpr_rows)

    # A detector that almost never false-alarms has, in effect, a stricter
    # threshold, so comparing detection rates at a fixed 0.5 confuses
    # discrimination with calibration. These thresholds give every detector the
    # same false-alarm budget as v1, which makes the detection rates comparable.
    target = fpr_rows[0]["FPR on 19,000 held-out %"] / 100
    matched = {n: float(np.quantile(clean_ref[n], 1 - target)) for n in dets}
    print(f"  thresholds matched to v1's {100 * target:.2f}% false-alarm rate: "
          + ", ".join(f"{n} {matched[n]:.4f}" for n in dets))

    # ---------------- Table M ----------------
    attack_order = ([("FGSM", e) for e in eps_list] + [("PGD", e) for e in eps_list]
                    + [(a, e) for a in ATTACKS_4B for e in eps_list])
    rows = []
    for name, e in attack_order:
        key = f"{name}_{e}"
        m = masks[key]
        row = {"Attack": name, "eps": f"{e}/255",
               "Seen in training?": "yes" if name == "FGSM" else "NO (unseen)",
               "Attack success %": round(float(100 * m.mean()), 2)}
        for n in dets:
            s = score(n, feats[key])
            row[f"{n} det@0.5 %"] = (
                round(float(np.mean(s[m] > THRESHOLD) * 100), 2) if m.any() else None)
            row[f"{n} det@matchedFPR %"] = (
                round(float(np.mean(s[m] > matched[n]) * 100), 2) if m.any() else None)
            row[f"{n} AUROC"] = round(float(roc_auc_score(
                np.r_[np.zeros(len(clean_ref[n])), np.ones(len(s))],
                np.r_[clean_ref[n], s])), 3)
        rows.append(row)
    table = pd.DataFrame(rows)

    # ---------------- feature importance, three ways ----------------
    X_eval = np.concatenate([feats["clean"]] + [feats[f"FGSM_{e}"] for e in eps_list])
    y_eval = np.concatenate([np.zeros(len(feats["clean"]))]
                            + [np.ones(len(feats[f"FGSM_{e}"]))] * len(eps_list))

    # (a) single-feature AUROC: how well each feature alone separates clean from FGSM
    single = {}
    for j, nm in enumerate(FEATURE_NAMES_V2):
        a = roc_auc_score(y_eval, X_eval[:, j])
        single[nm] = round(float(max(a, 1 - a)), 3)      # direction-free

    # (b) standardised logistic-regression weight in v2-LR
    coefs = dict(zip(FEATURE_NAMES_V2, dets["v2-LR"][0][-1].coef_[0]))

    # (c) permutation importance for the MLP, drop in AUROC when a column is shuffled
    perm = permutation_importance(dets["v2-MLP"][0], X_eval, y_eval, scoring="roc_auc",
                                  n_repeats=10, random_state=config.SEED)
    imp = pd.DataFrame({
        "Feature": FEATURE_NAMES_V2,
        "In v1?": ["yes" if j < 4 else "no" for j in range(len(FEATURE_NAMES_V2))],
        "Single-feature AUROC": [single[n] for n in FEATURE_NAMES_V2],
        "v2-LR weight": [round(float(coefs[n]), 3) for n in FEATURE_NAMES_V2],
        "v2-MLP permutation drop": [round(float(v), 4) for v in perm.importances_mean],
    }).sort_values("Single-feature AUROC", ascending=False)

    # ---------------- the saturation diagnostic ----------------
    jc, jl = FEATURE_NAMES_V2.index("jpeg_change"), FEATURE_NAMES_V2.index("jpeg_change_logit")
    conf = FEATURE_NAMES_V2.index("confidence")
    sat_rows = []
    for key in ["clean"] + [f"{n}_{e}" for n in ("FGSM", "PGD") for e in eps_list]:
        X = feats[key]
        sat_rows.append({
            "Images": key,
            "median jpeg_change (prob)": round(float(np.median(X[:, jc])), 5),
            "median jpeg_change_logit": round(float(np.median(X[:, jl])), 4),
            "confidence > 0.99 %": round(float(100 * np.mean(X[:, conf] > 0.99)), 2),
            "confidence > 0.9999 %": round(float(100 * np.mean(X[:, conf] > 0.9999)), 2)})
    sat = pd.DataFrame(sat_rows)

    # ---------------- report ----------------
    print("")
    print("TABLE M -- detector v1 vs v2 on all 18 attack sets")
    print(table.to_string(index=False))
    print("")
    print("FALSE ALARMS ON CLEAN IMAGES")
    print(fpr_table.to_string(index=False))
    print("")
    print("FEATURE IMPORTANCE")
    print(imp.to_string(index=False))
    print("")
    print("SATURATION DIAGNOSTIC -- is the probability pinned near 0 or 1?")
    print(sat.to_string(index=False))
    print("")
    print("THE PREDICTION UNDER TEST")
    print(f"  jpeg_change       single-feature AUROC {single['jpeg_change']:.3f}")
    print(f"  jpeg_change_logit single-feature AUROC {single['jpeg_change_logit']:.3f}")
    print(f"  logit margin separates clean from FGSM better: "
          f"{single['jpeg_change_logit'] > single['jpeg_change']}")
    print("  ablation -- does the logit feature ALONE recover FGSM detection?")
    for e in eps_list:
        r = table[(table["Attack"] == "FGSM") & (table["eps"] == f"{e}/255")].iloc[0]
        print(f"    FGSM {e}/255 det@matchedFPR:  v1 {r['v1 det@matchedFPR %']:6.2f}%"
              f" -> v1+logit {r['v1+logit det@matchedFPR %']:6.2f}%"
              f" -> v2-LR {r['v2-LR det@matchedFPR %']:6.2f}%")

    table.to_csv(res / "table_m_detector_v2.csv", index=False)
    fpr_table.to_csv(res / "table_m_fpr.csv", index=False)
    imp.to_csv(res / "table_m_importance.csv", index=False)
    sat.to_csv(res / "table_m_saturation.csv", index=False)
    print("")
    print("Saved -> table_m_detector_v2.csv, table_m_fpr.csv, table_m_importance.csv, "
          "table_m_saturation.csv")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
