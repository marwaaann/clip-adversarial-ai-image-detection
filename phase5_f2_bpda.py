"""
PHASE 5 -- Table F2: can an attacker who KNOWS about the JPEG step beat it, on the
FINAL system?

Table F answered this for the original classifier (CLIP + logistic regression) and
the original 4-feature detector. Both have since been replaced, so this reruns Step 8's
attack unchanged on the system the project ships:

  defence:   image -> JPEG q75 -> CLIP ViT-B/32 + MLP head
  attack:    50-step PGD, alpha = eps/4, straight through the JPEG with BPDA
             (Step 8's own JPEGDefendedCLIP and run_adaptive_pgd, imported, not copied)
  detector:  the final detector, v2-LR, at both of its thresholds

The detector columns follow Table F's convention: the share of ALL attacked images
flagged, not only the successful ones, so F and F2 compare like with like.

SIZE. Table F attacked all 2,000 images. At 2,000 this measured 4.26 h (two real
batches, 159.6 s each for 64 images), over the 2.5 h budget, so F2 attacks the 1,000
held-out images v2-LR never trained on: 2.13 h. The detector columns were always going
to be measured on those 1,000; the accuracy columns are on 1,000 instead of 2,000, and
the oblivious column is re-measured on the same 1,000 rather than read from E2, so
every column in a row describes the same images.

Output: results/table_f2_adaptive_attack_mlp.csv
        results/phase4/mlp_adv_bpda.pt   (the adaptive images, so reruns are cheap)

Run:  python phase5_f2_bpda.py --probe   time real batches, estimate, do nothing else
      python phase5_f2_bpda.py           resumable: checkpoints every 5 batches
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import torch.nn as nn

import config
import phase4_common as p4
from models import DEVICE, accuracy
from phase4_features_v2 import extract_features_v2_chunked
from step8_adaptive_attack import (ATTACK_BATCH, JPEG_QUALITY, STRONG_STEPS,
                                   JPEGDefendedCLIP, run_adaptive_pgd)

BPDA_FILE = p4.PHASE4 / "mlp_adv_bpda.pt"
DETECTOR = "v2-LR"
MAX_HOURS = 2.5


class OutOfTime(Exception):
    pass


class WithDeadline(nn.Module):
    """Checks the clock on every forward pass, i.e. every PGD step.

    Step 8's loop only looks at time between epsilons, which is the guard that let
    Table N overrun. Wrapping the model makes the check per step without copying
    Step 8's attack code; Step 8 saves every 5 batches, so a stop loses at most that.
    """

    def __init__(self, model, deadline):
        super().__init__()
        self.model, self.deadline = model, deadline

    def forward(self, x):
        if time.time() > self.deadline:
            raise OutOfTime()
        return self.model(x)


def probe(defended, images, labels):
    """Two real batches at 4/255, then the cost of the whole table."""
    import torchattacks
    attack = torchattacks.PGD(defended, eps=4 / 255, alpha=1 / 255,
                              steps=STRONG_STEPS, random_start=True)
    times = []
    for b in range(2):
        x = images[b * ATTACK_BATCH:(b + 1) * ATTACK_BATCH].to(DEVICE)
        y = labels[b * ATTACK_BATCH:(b + 1) * ATTACK_BATCH].to(DEVICE)
        torch.cuda.synchronize()
        t0 = time.time()
        attack(x, y)
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        print(f"  batch {b + 1}: {times[-1]:.1f} s for {len(x)} images", flush=True)
    per_batch = max(times)                      # the slower one, to be safe
    batches = -(-len(images) // ATTACK_BATCH)
    total_h = per_batch * batches * len(config.EPSILONS) / 3600
    print(f"\n{batches} batches x {len(config.EPSILONS)} epsilons at {per_batch:.1f} s "
          f"= {total_h:.2f} h of attack, plus ~5 min to score")


def main(run_probe=False):
    torch.manual_seed(config.SEED)
    res = Path(config.RESULTS_DIR)
    data = torch.load(p4.ADV_FILE)
    _, te = p4.detector_split(len(data["clean"]))
    images, labels = data["clean"][te], data["labels"][te]      # the 1,000 held-out
    classifier = p4.load_mlp_classifier()
    defended = JPEGDefendedCLIP(classifier).to(DEVICE).eval()
    guarded = WithDeadline(defended, time.time() + MAX_HOURS * 3600)
    print(f"BPDA PGD: {STRONG_STEPS} steps, JPEG q{JPEG_QUALITY}, batch {ATTACK_BATCH}, "
          f"{len(images)} images, final classifier")

    if run_probe:
        probe(defended, images, labels)       # costs the 1,000 held-out images
        return

    # ---- stage 1: the adaptive attack, resumable (Step 8's own loop) ----
    bpda = torch.load(BPDA_FILE) if BPDA_FILE.exists() else {"labels": labels}
    for eps in config.EPSILONS:
        e = round(eps * 255)
        key = f"BPDA_{e}"
        if key in bpda:
            print(f"[{key}] already done -> skipping")
            continue
        print(f"=== adaptive PGD, eps {e}/255 ===")
        t0 = time.time()
        try:
            run_adaptive_pgd(guarded, images, labels, eps, f"BPDA {e}/255",
                             bpda, key, BPDA_FILE)
        except OutOfTime:
            done = len(bpda.get(key + "_partial", []))
            print("")
            raise SystemExit(f"STOPPED at the {MAX_HOURS} h guard during {key}: "
                             f"{done}/{len(images)} images of it are saved in "
                             f"{BPDA_FILE.name}. Rerun to carry on.")
        print(f"  done in {(time.time() - t0) / 60:.1f} min -> saved {key}", flush=True)

    # ---- stage 2: did the defence hold, and does the final detector still fire? ----
    pipe, cols = p4.load_detector(DETECTOR)
    thresholds = {"0.5": 0.5, "matched": p4.matched_threshold(DETECTOR)}
    obl_feats = np.load(p4.PHASE4 / "features_v2.npz")      # held-out half, Table M

    rows = []
    for eps in config.EPSILONS:
        e = round(eps * 255)
        adv = bpda[f"BPDA_{e}"]
        row = {
            "eps": f"{e}/255",
            "MLP+JPEG, oblivious PGD %": round(accuracy(defended, data[f"PGD_{e}"][te],
                                                        labels), 2),
            "MLP+JPEG, adaptive BPDA PGD %": round(accuracy(defended, adv, labels), 2),
            "MLP alone, adaptive images %": round(accuracy(classifier, adv, labels), 2),
            "max pixel change /255": round((adv - images).abs().max().item() * 255, 2),
        }
        X_ad = extract_features_v2_chunked(classifier, adv, bs=128, label=f"BPDA_{e}")
        s_obl = pipe.predict_proba(obl_feats[f"PGD_{e}"][:, cols])[:, 1]
        s_ad = pipe.predict_proba(X_ad[:, cols])[:, 1]
        for tn, t in thresholds.items():
            row[f"{DETECTOR} on oblivious PGD @{tn} %"] = round(float(np.mean(s_obl > t) * 100), 1)
            row[f"{DETECTOR} on adaptive PGD @{tn} %"] = round(float(np.mean(s_ad > t) * 100), 1)
        rows.append(row)
        print(f"  eps {e}/255: defence {row['MLP+JPEG, oblivious PGD %']:.2f}% "
              f"(oblivious) -> {row['MLP+JPEG, adaptive BPDA PGD %']:.2f}% (adaptive)")

    table = pd.DataFrame(rows)
    print(f"\nTABLE F2 -- adaptive BPDA attack vs the JPEG defence, final system, "
          f"{len(images)} images\n")
    print(table.to_string(index=False))
    out = res / "table_f2_adaptive_attack_mlp.csv"
    table.to_csv(out, index=False)
    print("\nSaved ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    main(run_probe=ap.parse_args().probe)
