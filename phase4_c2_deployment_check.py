"""
PHASE 4c2 -- Does the 0.00% false-alarm rate survive on images that are not
pristine PNGs?

Table M reported detector v2-LR flagging 0 of 20,000 clean images. That number
was measured on CIFAKE's own files, which are PNG: lossless, never compressed,
never resized. The strongest feature in v2 is cos_jpeg75, which measures how far
CLIP's embedding moves when the image is re-saved as JPEG q75. On a pristine PNG
that movement is tiny (median 0.000019). On an image that has ALREADY been
through JPEG, a further q75 re-save may move the embedding much more -- in which
case the detector would call an ordinary photograph an attack.

That is a deployment question, not an academic one: a real user uploads a JPEG
off a phone or a website, not a lossless 32x32 PNG from a research dataset.

Three conditions, all CLEAN images, no attacks anywhere in this script:

  (a) GenImage, 3,500 real + 3,500 fake, originally JPEG. Note this changes two
      things at once -- compression AND content -- since the reals are ImageNet
      photographs and the fakes come from seven generators CIFAKE never saw. It
      is the most realistic condition and the least controlled.

  (b) The 19,000 held-out CIFAKE clean images re-saved as JPEG q90, q75 and q50
      before being tested. Same images, same content, only the compression
      changes, so this isolates the effect cleanly.

  (c) The same 19,000 after a downscale-upscale, 32 -> 24 -> 32. Resizing is the
      other thing that happens to real images in transit.

Both detectors are scored at both operating points: the 0.5 threshold they were
fitted with, and the threshold matched to v1's 1.59% false-alarm rate on
pristine images, which is the fair-comparison point from Table M. The matched
threshold for v2-LR is far BELOW 0.5, so it flags more readily; the 0.5 point is
the one a prototype would actually ship.

Output: results/table_m2_deployment_check.csv

Run:  python phase4_c2_deployment_check.py    (about 20 min, hard-capped at 3h)
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

import config
import phase4_common as p4
from check_detector_fpr import held_out_mask
from phase4_features_v2 import (FEATURE_NAMES_V2, extract_features_v2_chunked)
from step5_attack_detector import jpeg_resave

MAX_HOURS = 3.0
BS = 128
TARGET_FPR = 0.0159                   # v1's measured rate on pristine held-out images
FEATS_M2 = p4.PHASE4 / "features_m2.npz"
DETECTORS = ["v1", "v2-LR"]


def load_detector(name):
    d = joblib.load(p4.PHASE4 / f"detector_{name}.joblib")
    return d["pipeline"], d["columns"]


def down_up(images, mid=24):
    small = F.interpolate(images, size=(mid, mid), mode="bilinear", align_corners=False)
    return F.interpolate(small, size=images.shape[-2:], mode="bilinear",
                         align_corners=False).clamp(0, 1)


def genimage_tensor():
    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    ds = datasets.ImageFolder(config.GENIMAGE_DIR, transform=tf)
    xs = torch.stack([ds[i][0] for i in range(len(ds))])
    return xs, np.array(ds.targets), ds.class_to_idx


def main():
    t_start = time.time()
    res = Path(config.RESULTS_DIR)
    model = p4.load_mlp_classifier()

    # ---- the pristine reference, already computed in Phase 4c ----
    d20 = np.load(p4.PHASE4 / "features_v2_clean20k.npz")
    kept, _ = held_out_mask(len(d20["X"]))
    X_pristine = d20["X"][kept]
    print(f"pristine reference: {len(X_pristine)} held-out clean CIFAKE images (PNG)")

    dets = {n: load_detector(n) for n in DETECTORS}
    thresholds = {}
    for n, (pipe, cols) in dets.items():
        s = pipe.predict_proba(X_pristine[:, cols])[:, 1]
        thresholds[n] = {"0.5": 0.5,
                         "matched": float(np.quantile(s, 1 - TARGET_FPR))}
        print(f"  {n}: 0.5 threshold gives {100 * np.mean(s > 0.5):.2f}% FPR; "
              f"matched threshold {thresholds[n]['matched']:.4f} gives "
              f"{100 * np.mean(s > thresholds[n]['matched']):.2f}%")

    # ---- build the non-pristine conditions lazily, one at a time ----
    base_xs = None

    def cifake_base():
        nonlocal base_xs
        if base_xs is None:
            xs, _ = p4.clean_test_20k()
            base_xs = xs[torch.from_numpy(kept)]
        return base_xs

    conditions = [
        ("CIFAKE pristine PNG (reference)", lambda: None),      # features already in hand
        ("CIFAKE JPEG q90", lambda: jpeg_resave(cifake_base(), quality=90)),
        ("CIFAKE JPEG q75", lambda: jpeg_resave(cifake_base(), quality=75)),
        ("CIFAKE JPEG q50", lambda: jpeg_resave(cifake_base(), quality=50)),
        ("CIFAKE downscale-upscale 32-24-32", lambda: down_up(cifake_base(), mid=24)),
        ("GenImage all (original JPEG)", None),
    ]

    have = dict(np.load(FEATS_M2)) if FEATS_M2.exists() else {}
    gen_y = None

    for name, build in conditions:
        if name.startswith("CIFAKE pristine"):
            have[name] = X_pristine
            continue
        if name in have:
            print(f"  {name}: cached")
            continue
        if (time.time() - t_start) / 3600 > MAX_HOURS:
            np.savez(FEATS_M2, **{k: v for k, v in have.items()
                                  if not k.startswith("CIFAKE pristine")})
            raise SystemExit(f"\nSTOPPED at the {MAX_HOURS}h guard. "
                             f"Finished conditions are saved in {FEATS_M2}.")
        t0 = time.time()
        if name.startswith("GenImage"):
            xs, gen_y, mapping = genimage_tensor()
            print(f"  GenImage: {len(xs)} images, classes {mapping}")
        else:
            xs = build()
        have[name] = extract_features_v2_chunked(model, xs, bs=BS, chunk=4000, label=name)
        np.savez(FEATS_M2, **{k: v for k, v in have.items()
                              if not k.startswith("CIFAKE pristine")})
        print(f"  {name}: {len(xs)} images in {(time.time() - t0) / 60:.1f} min, "
              f"checkpointed", flush=True)
        del xs

    if gen_y is None:          # the GenImage features were cached, so re-read the labels
        gen_y = np.array(datasets.ImageFolder(config.GENIMAGE_DIR).targets)

    # ---- score every condition ----
    jc = FEATURE_NAMES_V2.index("cos_jpeg75")
    jl = FEATURE_NAMES_V2.index("jpeg_change_logit")
    rows = []
    for name, _ in conditions:
        X = have[name]
        row = {"Clean images": name, "n": len(X),
               "median cos_jpeg75": round(float(np.median(X[:, jc])), 6),
               "median jpeg_change_logit": round(float(np.median(X[:, jl])), 3)}
        for n, (pipe, cols) in dets.items():
            s = pipe.predict_proba(X[:, cols])[:, 1]
            for tname, thr in thresholds[n].items():
                row[f"{n} @{tname} FPR %"] = round(float(np.mean(s > thr) * 100), 2)
        rows.append(row)

    # GenImage split by class, since its two halves differ in origin
    for label, cls in (("GenImage REAL only (ImageNet)", 1),
                       ("GenImage FAKE only (7 generators)", 0)):
        X = have["GenImage all (original JPEG)"][gen_y == cls]
        row = {"Clean images": label, "n": len(X),
               "median cos_jpeg75": round(float(np.median(X[:, jc])), 6),
               "median jpeg_change_logit": round(float(np.median(X[:, jl])), 3)}
        for n, (pipe, cols) in dets.items():
            s = pipe.predict_proba(X[:, cols])[:, 1]
            for tname, thr in thresholds[n].items():
                row[f"{n} @{tname} FPR %"] = round(float(np.mean(s > thr) * 100), 2)
        rows.append(row)

    table = pd.DataFrame(rows)
    print("")
    print("TABLE M2 -- false alarms on CLEAN images that are not pristine PNGs")
    print(table.to_string(index=False))

    out = res / "table_m2_deployment_check.csv"
    table.to_csv(out, index=False)
    print("")
    print("Saved ->", out)
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
