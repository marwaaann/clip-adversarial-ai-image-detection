"""
PHASE 4c4 -- Detector v4: clean training images that are genuinely large photos
shrunk to 32x32.

Table M3 established why v3 could not fix GenImage, with numbers rather than
argument: v3's clean-processed training images reach cos_jpeg75 of at most
0.0588, while GenImage's CLEAN images have a median of 0.0881, and 84.4% of them
sit above anything v3 ever saw labelled clean. CIFAKE is natively 32x32, so the
fine detail a real downsample destroys is not there to destroy, and no
augmentation of 32x32 inputs can manufacture it.

v4 removes that limit by adding clean training images from the Tiny-GenImage
TRAIN split -- real ImageNet photographs and generated images, centre-cropped
and shrunk to 32x32 by exactly the same to_32x32 used to build the test set. Its
training set is therefore:

  * v3's CIFAKE-train processed images (clean) and FGSM after that processing
  * NEW: GenImage-train images at 32x32 (clean) and FGSM applied AFTER the
    downsampling, because the attacker controls the final 32x32 pixels

Still FGSM only, so PGD and the four Phase 4b attacks remain unseen. Same 11
features, same logistic regression.

OVERLAP. step1_download_datasets.py built the 7,000-image test set from the
validation split and then continued into the train split to fill gaps, so train
and test genuinely could overlap. Every candidate is hashed on its final 32x32
RGB pixels and dropped if it matches any test image or anything already
collected. The counts are printed and recorded.

WHAT A GOOD RESULT HERE WOULD AND WOULD NOT MEAN. v4 trains on GenImage-train
and is tested on GenImage-test, which are disjoint images from the SAME source.
Success would show generalisation to held-out images of a distribution the
detector has seen, not to an unseen source. That is why a third source never
used anywhere in this project is also tested. Note the CLASSIFIER is untouched,
so Table D's unseen-generator result is unaffected; it is the detector that now
has in-domain data.

Outputs:
    results/table_m4_detection.csv       v2-LR vs v3 vs v4 on all 18 attack sets
    results/table_m4_false_alarms.csv    every clean condition
    results/table_m4_weights.csv         what each detector relies on
    results/table_m4_provenance.csv      collection and overlap counts
    results/phase4/detector_v4.joblib

Run:  python phase4_c4_detector_v4.py    (about 20 min, hard-capped at 1.25 h)
"""
import hashlib
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torchattacks
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import datasets

import config
import phase4_common as p4
from check_detector_fpr import held_out_mask
from improve_f_attacks import attack_in_batches
from phase4_c3_detector_v3 import HELDOUT_CONDITIONS
from phase4_features_v2 import FEATURE_NAMES_V2, extract_features_v2_chunked

MAX_HOURS = 1.25
BS = 128
TARGET_FPR = 0.0159
N_PER_CLASS = 1000                 # 1,000 real + 1,000 fake from GenImage train
N_EXTRA = 300                      # images from the never-used third source
GI_TRAIN = p4.PHASE4 / "genimage_train_v4.pt"
V4_FEATS = p4.PHASE4 / "features_v4_train.npz"
EXTRA_FEATS = p4.PHASE4 / "features_extra_source.npz"
ATTACKS_4B = ["BIM", "MI-FGSM", "APGD-CE", "Square"]

# A source used nowhere else in this project: large food photographs, shrunk the
# same way. It tests whether v4 generalises to downsampled photos in general or
# only to GenImage's own.
EXTRA_SOURCE = ("ethz/food101", "train", "image")


def phash(img):
    return hashlib.md5(np.asarray(img.convert("RGB"), dtype=np.uint8).tobytes()).hexdigest()


def guard(t_start, what):
    if (time.time() - t_start) / 3600 > MAX_HOURS:
        raise SystemExit(f"\nSTOPPED at the {MAX_HOURS}h guard before {what}.")


def test_hashes():
    return {phash(Image.open(p)) for p in Path(config.GENIMAGE_DIR).rglob("*.png")}


def collect_genimage_train(t_start):
    """GenImage-train images at 32x32, hash-disjoint from the 7,000 test images."""
    if GI_TRAIN.exists():
        d = torch.load(GI_TRAIN)
        print(f"  cached: {len(d['images'])} images, provenance on file")
        return d["images"], d["labels"], d["provenance"]

    from datasets import load_dataset
    from step1_download_datasets import to_32x32

    banned = test_hashes()
    print(f"  hashed {len(banned)} test images to exclude")

    stream = load_dataset("TheKernel01/Tiny-GenImage", split="train", streaming=True)
    gen_names = stream.features["generator"].names

    want = {"REAL": N_PER_CLASS, "FAKE": N_PER_CLASS}
    got = Counter()
    seen_hashes = set()
    imgs, labels, by_gen = [], [], Counter()
    n_rows = skipped_overlap = skipped_dupe = 0
    t0 = time.time()

    for row in stream:
        n_rows += 1
        gen = gen_names[row["generator"]]
        cls = "REAL" if gen == "Real" else "FAKE"
        if got[cls] >= want[cls]:
            if all(got[c] >= want[c] for c in want):
                break
            continue
        img = to_32x32(row["image"])
        h = phash(img)
        if h in banned:
            skipped_overlap += 1
            continue
        if h in seen_hashes:
            skipped_dupe += 1
            continue
        seen_hashes.add(h)
        imgs.append(torch.from_numpy(
            np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1))
        labels.append(1 if cls == "REAL" else 0)     # ImageFolder order: FAKE=0, REAL=1
        got[cls] += 1
        by_gen[gen] += 1
        if sum(got.values()) % 500 == 0:
            print(f"    collected {sum(got.values())}/{sum(want.values())} "
                  f"after {n_rows} rows ({time.time() - t0:.0f}s)", flush=True)

    images = torch.stack(imgs)
    labels = torch.tensor(labels)
    provenance = {"rows_streamed": n_rows, "collected": int(sum(got.values())),
                  "skipped_overlap_with_test": skipped_overlap,
                  "skipped_internal_duplicate": skipped_dupe,
                  "per_generator": dict(by_gen)}
    print(f"  collected {len(images)} images from {n_rows} rows in "
          f"{(time.time() - t0) / 60:.1f} min")
    print(f"  skipped {skipped_overlap} that matched a test image, "
          f"{skipped_dupe} internal duplicates")
    print(f"  per generator: {dict(by_gen)}")
    torch.save({"images": images, "labels": labels, "provenance": provenance}, GI_TRAIN)
    return images, labels, provenance


def build_v4_training(model, t_start):
    """v3's training rows plus GenImage-train clean and FGSM-after-downsampling."""
    if V4_FEATS.exists():
        d = np.load(V4_FEATS)
        print("  v4 extra training features cached")
        return d["X"], d["y"]

    images, labels, _ = collect_genimage_train(t_start)
    guard(t_start, "FGSM on the GenImage-train images")
    print("  FGSM on the downsampled GenImage-train images:")
    adv = []
    for eps in config.EPSILONS:
        t0 = time.time()
        adv.append(attack_in_batches(torchattacks.FGSM(model, eps=eps), images, labels,
                                     bs=config.BATCH_SIZE))
        print(f"    FGSM {round(eps * 255)}/255 in {(time.time() - t0) / 60:.1f} min",
              flush=True)

    guard(t_start, "v4 feature extraction")
    Xc = extract_features_v2_chunked(model, images, bs=BS, chunk=4000, label="gi-clean")
    Xa = [extract_features_v2_chunked(model, a, bs=BS, chunk=4000, label=f"gi-fgsm{i}")
          for i, a in enumerate(adv)]
    X = np.concatenate([Xc] + Xa)
    y = np.concatenate([np.zeros(len(Xc))] + [np.ones(len(a)) for a in Xa])
    np.savez(V4_FEATS, X=X, y=y)
    return X, y


def build_extra_source(model, t_start):
    """A few hundred large photos from a source used nowhere else, shrunk the same way."""
    if EXTRA_FEATS.exists():
        d = np.load(EXTRA_FEATS, allow_pickle=True)
        print("  extra-source features cached")
        return d["X"], str(d["name"])
    try:
        from datasets import load_dataset
        from step1_download_datasets import to_32x32
        repo, split, col = EXTRA_SOURCE
        stream = load_dataset(repo, split=split, streaming=True)
        xs = []
        for row in stream:
            xs.append(torch.from_numpy(
                np.asarray(to_32x32(row[col]), dtype=np.float32) / 255.0).permute(2, 0, 1))
            if len(xs) >= N_EXTRA:
                break
        images = torch.stack(xs)
        X = extract_features_v2_chunked(model, images, bs=BS, chunk=4000, label="extra")
        np.savez(EXTRA_FEATS, X=X, name=np.array(repo, dtype=object))
        print(f"  extra source {repo}: {len(images)} large photos shrunk to 32x32")
        return X, repo
    except Exception as exc:
        print(f"  EXTRA SOURCE UNAVAILABLE: {type(exc).__name__}: {str(exc)[:200]}")
        return None, None


def main():
    t_start = time.time()
    res = Path(config.RESULTS_DIR)
    eps_list = [round(e * 255) for e in config.EPSILONS]
    model = p4.load_mlp_classifier()

    dets = {}
    for name in ("v2-LR", "v3"):
        d = joblib.load(p4.PHASE4 / f"detector_{name}.joblib")
        dets[name] = (d["pipeline"], d["columns"])

    print("Building detector v4's training set:")
    X3 = np.load(p4.PHASE4 / "features_v3_train.npz", allow_pickle=True)
    X4e, y4e = build_v4_training(model, t_start)
    X_tr = np.concatenate([X3["X"], X4e])
    y_tr = np.concatenate([X3["y"], y4e])
    print(f"  v4 trains on {len(X_tr)} rows: {int((y_tr == 0).sum())} clean, "
          f"{int((y_tr == 1).sum())} FGSM "
          f"({int((X3['y'] == 0).sum())} clean from CIFAKE-train processed, "
          f"{int((y4e == 0).sum())} from GenImage-train)")

    cols_all = list(range(len(FEATURE_NAMES_V2)))
    v4 = make_pipeline(StandardScaler(),
                       LogisticRegression(class_weight="balanced", max_iter=5000))
    v4.fit(X_tr, y_tr)
    dets["v4"] = (v4, cols_all)
    _, _, prov = collect_genimage_train(t_start)
    joblib.dump({"pipeline": v4, "columns": cols_all,
                 "feature_names": FEATURE_NAMES_V2, "provenance": prov},
                p4.PHASE4 / "detector_v4.joblib")

    print("")
    print("A source used nowhere else in this project:")
    X_extra, extra_name = build_extra_source(model, t_start)

    # ---------------- cached evaluation data ----------------
    d20 = np.load(p4.PHASE4 / "features_v2_clean20k.npz")
    kept, _ = held_out_mask(len(d20["X"]))
    X_pristine = d20["X"][kept]
    attack_feats = dict(np.load(p4.PHASE4 / "features_v2.npz"))
    masks = dict(np.load(p4.PHASE4 / "success_masks.npz"))
    m2 = dict(np.load(p4.PHASE4 / "features_m2.npz"))
    heldout = dict(np.load(p4.PHASE4 / "features_v3_heldout.npz"))
    gen_y = np.array(datasets.ImageFolder(config.GENIMAGE_DIR).targets)

    def score(n, X):
        pipe, cols = dets[n]
        return pipe.predict_proba(X[:, cols])[:, 1]

    matched = {n: float(np.quantile(score(n, X_pristine), 1 - TARGET_FPR)) for n in dets}
    print("")
    print("  matched thresholds: " + ", ".join(f"{n} {matched[n]:.4f}" for n in dets))

    pristine_ref = {n: score(n, X_pristine) for n in dets}
    n_s = 5000
    mixed_ref = {n: np.concatenate([score(n, X_pristine[:n_s])]
                                   + [score(n, heldout[k]) for k, _ in HELDOUT_CONDITIONS])
                 for n in dets}

    # ---------------- Table M4a: detection ----------------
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
            row[f"{n} AUROC mixed"] = round(float(roc_auc_score(
                np.r_[np.zeros(len(mixed_ref[n])), np.ones(len(s))],
                np.r_[mixed_ref[n], s])), 3)
        rows.append(row)
    det_table = pd.DataFrame(rows)

    # ---------------- Table M4b: false alarms ----------------
    ga = m2["GenImage all (original JPEG)"]
    conditions = [("CIFAKE pristine PNG (reference)", X_pristine)]
    for k in ["CIFAKE JPEG q90", "CIFAKE JPEG q75", "CIFAKE JPEG q50",
              "CIFAKE downscale-upscale 32-24-32"]:
        conditions.append((k, m2[k]))
    conditions += [("GenImage TEST all (held out)", ga),
                   ("GenImage TEST REAL only (ImageNet)", ga[gen_y == 1]),
                   ("GenImage TEST FAKE only (7 generators)", ga[gen_y == 0])]
    conditions += [(k, heldout[k]) for k, _ in HELDOUT_CONDITIONS]
    if X_extra is not None:
        conditions.append((f"NEVER-SEEN SOURCE: {extra_name} shrunk to 32x32", X_extra))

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

    w = pd.DataFrame({"Feature": FEATURE_NAMES_V2,
                      "v2-LR": [round(float(x), 3) for x in dets["v2-LR"][0][-1].coef_[0]],
                      "v3": [round(float(x), 3) for x in dets["v3"][0][-1].coef_[0]],
                      "v4": [round(float(x), 3) for x in v4[-1].coef_[0]]})

    prov_table = pd.DataFrame([{"Item": k, "Value": str(v)} for k, v in prov.items()])

    print("")
    print("TABLE M4a -- detection on successful adversarial examples")
    print(det_table.to_string(index=False))
    print("")
    print("TABLE M4b -- false alarms on CLEAN images")
    print(fa_table.to_string(index=False))
    print("")
    print("WEIGHTS")
    print(w.to_string(index=False))
    print("")
    print("PROVENANCE OF v4's GENIMAGE-TRAIN IMAGES")
    print(prov_table.to_string(index=False))

    det_table.to_csv(res / "table_m4_detection.csv", index=False)
    fa_table.to_csv(res / "table_m4_false_alarms.csv", index=False)
    w.to_csv(res / "table_m4_weights.csv", index=False)
    prov_table.to_csv(res / "table_m4_provenance.csv", index=False)
    print("")
    print("Saved -> table_m4_detection.csv, table_m4_false_alarms.csv, "
          "table_m4_weights.csv, table_m4_provenance.csv")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
