"""
PHASE 4c3 -- Detector v3: trained on clean images that have been processed.

Table M2's finding: detector v2-LR flags 94.79% of GenImage's CLEAN images as
attacked, because its strongest feature reads "this image has lost fine detail"
as "this image has been perturbed". Its clean training class contained only
pristine lossless 32x32 PNGs, so it had never been shown a clean image that had
been compressed or resampled.

v3 changes the TRAINING DATA and nothing else -- same 11 features, same logistic
regression, same clean-vs-FGSM-only signal, so PGD and the four Phase 4b attacks
remain unseen:

  * every training image gets an independently drawn realistic processing
    recipe (see phase4_processing.py): JPEG q50-95, downscale-upscale through
    random intermediate sizes with random resamplers, enlarge-then-shrink
    without antialiasing, and combinations, plus 15% left pristine so v3 does
    not forget the pristine case;
  * FGSM is then applied AFTER that processing, because the attacker controls
    the final 32x32 pixels that reach the detector, not some earlier version.

TRAINING DATA PROVENANCE. v1 and v2 trained on half of Step 4's attack subset,
which comes from CIFAKE's TEST split. v3 trains only on CIFAKE train, as
required. Within that, it draws from the 10,000-image validation split carved
out in Phase 3 -- images the MLP-head classifier itself never fitted. Training
on the other 90,000 would read confidence and entropy off a classifier that has
memorised them, which is not what those features look like at test time.
GenImage is never trained on and stays a held-out test.

HELD-OUT PROCESSING. The intermediate size 24, the Lanczos resampler and JPEG
quality 40 never appear in training, so the test conditions built from them
measure generalisation to processing v3 has not seen.

Outputs:
    results/table_m3_detection.csv      v1 vs v2-LR vs v3 on all 18 attack sets
    results/table_m3_false_alarms.csv   false alarms on every clean condition
    results/table_m3_weights.csv        what each detector relies on
    results/phase4/detector_v3.joblib   the fitted detector

Run:  python phase4_c3_detector_v3.py   (about 25 min, hard-capped at 2.5 h)
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torchattacks
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import datasets

import config
import improve_common as ic
import phase4_common as p4
import phase4_processing as proc
from check_detector_fpr import held_out_mask
from improve_f_attacks import attack_in_batches
from models import load_split
from phase4_features_v2 import FEATURE_NAMES_V2, extract_features_v2_chunked

MAX_HOURS = 2.5
BS = 128
TARGET_FPR = 0.0159                 # v1's rate on pristine held-out clean images
N_TRAIN_PER_CLASS = 1000            # 2,000 training images, matching v1/v2's scale
N_FPR_SAMPLE = 5000                 # images per held-out processing condition
V3_FEATS = p4.PHASE4 / "features_v3_train.npz"
V3_HELDOUT = p4.PHASE4 / "features_v3_heldout.npz"

ATTACKS_4B = ["BIM", "MI-FGSM", "APGD-CE", "Square"]

# the clean conditions built from processing v3 never saw
HELDOUT_CONDITIONS = [
    (f"HELD OUT: JPEG q{proc.HELDOUT_QUALITY} (below training range)",
     [("jpeg", proc.HELDOUT_QUALITY)]),
    (f"HELD OUT: down-up mid={proc.HELDOUT_MID} bilinear",
     [("downup", proc.HELDOUT_MID, "bilinear")]),
    (f"HELD OUT: down-up mid={proc.HELDOUT_MID} {proc.HELDOUT_RESAMPLER}",
     [("downup", proc.HELDOUT_MID, proc.HELDOUT_RESAMPLER)]),
    (f"HELD OUT: bigshrink 256 then {proc.HELDOUT_RESAMPLER}",
     [("bigshrink", 256, proc.HELDOUT_RESAMPLER)]),
]


def guard(t_start, what):
    if (time.time() - t_start) / 3600 > MAX_HOURS:
        raise SystemExit(f"\nSTOPPED at the {MAX_HOURS}h guard before {what}. "
                         "Cached work is on disk; re-running resumes.")


def build_v3_training(model, t_start):
    """Processed clean images and FGSM applied after the processing."""
    if V3_FEATS.exists():
        d = np.load(V3_FEATS, allow_pickle=True)
        print("  v3 training features cached")
        return d["X"], d["y"], d["summary"].item()

    train_ds = load_split("train")
    y_train = np.array(train_ds.targets)
    _, va_idx = ic.train_val_indices(y_train)
    print(f"  validation split: {len(va_idx)} images the classifier never fitted")

    rng = np.random.default_rng(config.SEED)
    chosen = np.concatenate([
        rng.choice(va_idx[y_train[va_idx] == c], N_TRAIN_PER_CLASS, replace=False)
        for c in (0, 1)])
    chosen = np.sort(chosen)
    images = torch.stack([train_ds[int(i)][0] for i in chosen])
    labels = torch.tensor(y_train[chosen])
    print(f"  sampled {len(images)} images ({N_TRAIN_PER_CLASS} per class)")

    print("  applying random realistic processing ...")
    processed, recipes = proc.process_batch(images, rng, label="v3-train")
    summary = proc.recipe_summary(recipes)
    print(f"  recipe mix: {summary}")

    guard(t_start, "FGSM generation")
    print("  FGSM on the PROCESSED images (the attacker controls the final pixels):")
    adv = {}
    for eps in config.EPSILONS:
        e = round(eps * 255)
        t0 = time.time()
        adv[e] = attack_in_batches(torchattacks.FGSM(model, eps=eps), processed, labels,
                                   bs=config.BATCH_SIZE)
        print(f"    FGSM {e}/255 in {(time.time() - t0) / 60:.1f} min", flush=True)

    guard(t_start, "v3 feature extraction")
    print("  features for the v3 training set:")
    Xc = extract_features_v2_chunked(model, processed, bs=BS, chunk=4000, label="clean-proc")
    Xa = [extract_features_v2_chunked(model, adv[round(e * 255)], bs=BS, chunk=4000,
                                      label=f"fgsm{round(e * 255)}-proc")
          for e in config.EPSILONS]
    X = np.concatenate([Xc] + Xa)
    y = np.concatenate([np.zeros(len(Xc))] + [np.ones(len(a)) for a in Xa])
    np.savez(V3_FEATS, X=X, y=y, summary=np.array(summary, dtype=object))
    print(f"  v3 training set: {int((y == 0).sum())} clean-processed, "
          f"{int((y == 1).sum())} FGSM-after-processing")
    return X, y, summary


def build_heldout_conditions(model, base_images, t_start):
    """Clean images under processing settings that never appear in training."""
    have = dict(np.load(V3_HELDOUT)) if V3_HELDOUT.exists() else {}
    for name, ops in HELDOUT_CONDITIONS:
        if name in have:
            print(f"  {name}: cached")
            continue
        guard(t_start, name)
        t0 = time.time()
        xs = proc.apply_fixed(base_images, ops, label=name)
        have[name] = extract_features_v2_chunked(model, xs, bs=BS, chunk=4000, label=name)
        np.savez(V3_HELDOUT, **have)
        print(f"  {name}: {len(xs)} images in {(time.time() - t0) / 60:.1f} min",
              flush=True)
        del xs
    return {name: have[name] for name, _ in HELDOUT_CONDITIONS}


def main():
    t_start = time.time()
    res = Path(config.RESULTS_DIR)
    eps_list = [round(e * 255) for e in config.EPSILONS]
    model = p4.load_mlp_classifier()

    # ---------------- existing detectors and cached features ----------------
    dets = {}
    for name in ("v1", "v2-LR"):
        d = joblib.load(p4.PHASE4 / f"detector_{name}.joblib")
        dets[name] = (d["pipeline"], d["columns"])

    d20 = np.load(p4.PHASE4 / "features_v2_clean20k.npz")
    kept, _ = held_out_mask(len(d20["X"]))
    X_pristine = d20["X"][kept]
    attack_feats = dict(np.load(p4.PHASE4 / "features_v2.npz"))
    masks = dict(np.load(p4.PHASE4 / "success_masks.npz"))
    m2 = dict(np.load(p4.PHASE4 / "features_m2.npz"))
    gen_y = np.array(datasets.ImageFolder(config.GENIMAGE_DIR).targets)

    # ---------------- train v3 ----------------
    print("Building detector v3's training set (CIFAKE train, validation split only):")
    X_tr3, y_tr3, summary = build_v3_training(model, t_start)
    v3 = make_pipeline(StandardScaler(),
                       LogisticRegression(class_weight="balanced", max_iter=5000))
    v3.fit(X_tr3, y_tr3)
    cols_all = list(range(len(FEATURE_NAMES_V2)))
    dets["v3"] = (v3, cols_all)
    joblib.dump({"pipeline": v3, "columns": cols_all,
                 "feature_names": FEATURE_NAMES_V2, "recipe_mix": summary},
                p4.PHASE4 / "detector_v3.joblib")
    print("  saved ->", p4.PHASE4 / "detector_v3.joblib")

    # ---------------- held-out processing conditions ----------------
    print("")
    print(f"Clean images under HELD-OUT processing ({N_FPR_SAMPLE} images each):")
    base_xs, _ = p4.clean_test_20k()
    base = base_xs[torch.from_numpy(kept)][:N_FPR_SAMPLE]
    heldout = build_heldout_conditions(model, base, t_start)
    del base_xs, base

    def score(n, X):
        pipe, cols = dets[n]
        return pipe.predict_proba(X[:, cols])[:, 1]

    # thresholds matched to v1's pristine false-alarm rate, as in Table M
    matched = {n: float(np.quantile(score(n, X_pristine), 1 - TARGET_FPR)) for n in dets}
    print("")
    print("  matched thresholds: " + ", ".join(f"{n} {matched[n]:.4f}" for n in dets))

    # a mixed clean reference: what a deployed detector actually sees
    mixed_ref = {n: np.concatenate([score(n, X_pristine[:N_FPR_SAMPLE])]
                                   + [score(n, heldout[k]) for k, _ in HELDOUT_CONDITIONS])
                 for n in dets}
    pristine_ref = {n: score(n, X_pristine) for n in dets}

    # ---------------- Table M3a: detection ----------------
    order = ([("FGSM", e) for e in eps_list] + [("PGD", e) for e in eps_list]
             + [(a, e) for a in ATTACKS_4B for e in eps_list])
    rows = []
    for name, e in order:
        key = f"{name}_{e}"
        m = masks[key]
        row = {"Attack": name, "eps": f"{e}/255",
               "Seen in training?": "yes" if name == "FGSM" else "NO (unseen)"}
        for n in dets:
            s = score(n, attack_feats[key])
            row[f"{n} det@0.5 %"] = round(float(np.mean(s[m] > 0.5) * 100), 2)
            row[f"{n} det@matched %"] = round(float(np.mean(s[m] > matched[n]) * 100), 2)
            row[f"{n} AUROC pristine"] = round(float(roc_auc_score(
                np.r_[np.zeros(len(pristine_ref[n])), np.ones(len(s))],
                np.r_[pristine_ref[n], s])), 3)
            row[f"{n} AUROC mixed"] = round(float(roc_auc_score(
                np.r_[np.zeros(len(mixed_ref[n])), np.ones(len(s))],
                np.r_[mixed_ref[n], s])), 3)
        rows.append(row)
    det_table = pd.DataFrame(rows)

    # ---------------- Table M3b: false alarms ----------------
    conditions = [("CIFAKE pristine PNG (reference)", X_pristine)]
    for k in ["CIFAKE JPEG q90", "CIFAKE JPEG q75", "CIFAKE JPEG q50",
              "CIFAKE downscale-upscale 32-24-32", "GenImage all (original JPEG)"]:
        if k in m2:
            conditions.append((k, m2[k]))
    ga = m2["GenImage all (original JPEG)"]
    conditions += [("GenImage REAL only (ImageNet)", ga[gen_y == 1]),
                   ("GenImage FAKE only (7 generators)", ga[gen_y == 0])]
    conditions += [(k, heldout[k]) for k, _ in HELDOUT_CONDITIONS]

    jc = FEATURE_NAMES_V2.index("cos_jpeg75")
    fa_rows = []
    for name, X in conditions:
        row = {"Clean images": name, "n": len(X),
               "median cos_jpeg75": round(float(np.median(X[:, jc])), 6)}
        for n in dets:
            s = score(n, X)
            row[f"{n} @0.5 %"] = round(float(np.mean(s > 0.5) * 100), 2)
            row[f"{n} @matched %"] = round(float(np.mean(s > matched[n]) * 100), 2)
        fa_rows.append(row)
    fa_table = pd.DataFrame(fa_rows)

    # ---------------- weights ----------------
    w = pd.DataFrame({
        "Feature": FEATURE_NAMES_V2,
        "v2-LR weight": [round(float(x), 3) for x in dets["v2-LR"][0][-1].coef_[0]],
        "v3 weight": [round(float(x), 3) for x in v3[-1].coef_[0]],
    })
    w["change"] = (w["v3 weight"] - w["v2-LR weight"]).round(3)

    print("")
    print("TABLE M3a -- detection on successful adversarial examples")
    print(det_table.to_string(index=False))
    print("")
    print("TABLE M3b -- false alarms on CLEAN images")
    print(fa_table.to_string(index=False))
    print("")
    print("WHAT CHANGED IN THE WEIGHTS")
    print(w.to_string(index=False))

    det_table.to_csv(res / "table_m3_detection.csv", index=False)
    fa_table.to_csv(res / "table_m3_false_alarms.csv", index=False)
    w.to_csv(res / "table_m3_weights.csv", index=False)
    print("")
    print("Saved -> table_m3_detection.csv, table_m3_false_alarms.csv, table_m3_weights.csv")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
