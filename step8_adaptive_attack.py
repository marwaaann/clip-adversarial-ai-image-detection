"""
STEP 8 -- Can an attacker who KNOWS about the JPEG step beat it?

Step 7 showed JPEG q75 rescues the CLIP detector: PGD went from 0.00% back to ~93%.
But that assumed the attacker did not know JPEG was there. This step removes that
assumption, which is the only honest way to judge a defence.

THE PROBLEM FOR THE ATTACKER: JPEG is not differentiable. You cannot ask "which way
should I nudge this pixel?" through a lossy compressor, so the usual gradient is
unavailable. That blocked gradient is why the defence LOOKED strong.

BPDA (Backward Pass Differentiable Approximation), Athalye et al. 2018:
JPEG barely changes the image, so jpeg(x) is approximately x. So:
  - FORWARD  pass: use the real JPEG, so the attacker optimises the true pipeline.
  - BACKWARD pass: pretend JPEG was the identity function, and let the gradient
                   flow straight through it.
In code that is one line -- the "straight-through estimator":
      x + (jpeg(x) - x).detach()
The value equals jpeg(x); the gradient equals 1, as if JPEG were not there.

We then run PGD (50 steps) against the full JPEG + CLIP pipeline and ask two things:
  1. Does the JPEG defence still hold?            (compare with Table E)
  2. Does Step 5's attack detector still fire?    (the "shared point of failure")

Attacks run in fp32, no autocast, so gradients are exact.

Output: results/table_f_adaptive_attack.csv
        results/clip_adv_bpda.pt   (the adaptive images, so reruns are cheap)

Run:  python step8_adaptive_attack.py   (needs Step 4's clip_adv_images.pt)
SLOW: 50-step PGD through CLIP takes roughly 45 minutes per epsilon. The script saves
      after each epsilon and skips epsilons already done, so you can just run it again
      if it is interrupted.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchattacks
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from models import DEVICE, accuracy, load_clip_detector
# Reuse Step 5's own functions so "JPEG" and "the detector" mean exactly what they
# meant in Steps 5 and 7. Importing is safe: step5 only defines things on import.
from step5_attack_detector import FEATURE_NAMES, extract_features, jpeg_resave

JPEG_QUALITY = 75
STRONG_STEPS = 50
BPDA_FILE = "clip_adv_bpda.pt"

# Bigger than config.BATCH_SIZE on purpose. Every PGD step here has to copy the batch
# to the CPU for real JPEG and copy it back, which forces a GPU sync, so the run is
# dominated by per-batch overhead rather than by GPU memory. Larger batches mean far
# fewer round trips. This does not change the attack: PGD works on each image
# independently, and CLIP uses LayerNorm (not BatchNorm), so batching is neutral.
ATTACK_BATCH = 64
SAVE_EVERY = 5          # checkpoint every 5 batches, so an interruption costs minutes


# ============================================================ the BPDA defence model
class JPEGStraightThrough(nn.Module):
    """Real JPEG going forwards, identity going backwards.

    This is the whole BPDA trick. Without it the gradient through JPEG is useless.
    """

    def forward(self, x):
        jpeg = jpeg_resave(x.detach().cpu(), quality=JPEG_QUALITY).to(x.device)
        return x + (jpeg - x).detach()     # value = jpeg(x), gradient = 1


class JPEGDefendedCLIP(nn.Module):
    """The deployed system from Step 7: compress the image, then classify it."""

    def __init__(self, detector):
        super().__init__()
        self.jpeg = JPEGStraightThrough()
        self.detector = detector

    def forward(self, x):
        return self.detector(self.jpeg(x))


# ============================================================ the adaptive attack
def run_adaptive_pgd(defended, images, labels, eps, label, bpda, key, bpda_path):
    """PGD against the JPEG + CLIP pipeline, using the straight-through gradient.

    Saves partial progress every SAVE_EVERY batches under key + "_partial", and picks
    up from there on a rerun, so an interrupted run loses minutes rather than hours.
    """
    part_key = key + "_partial"
    chunks, start = [], 0
    if part_key in bpda:
        chunks = [bpda[part_key]]
        start = len(bpda[part_key])
        print(f"  resuming from image {start}/{len(images)}")

    attack = torchattacks.PGD(defended, eps=eps, alpha=eps / 4,
                              steps=STRONG_STEPS, random_start=True)
    todo = list(range(start, len(images), ATTACK_BATCH))
    t0 = time.time()
    for b, i in enumerate(todo, start=1):
        x = images[i:i + ATTACK_BATCH].to(DEVICE)
        y = labels[i:i + ATTACK_BATCH].to(DEVICE)
        chunks.append(attack(x, y).detach().cpu())
        if b % SAVE_EVERY == 0:
            bpda[part_key] = torch.cat(chunks)
            torch.save(bpda, bpda_path)
        el = time.time() - t0
        print(f"\r    {label} batch {b}/{len(todo)} | {el / 60:5.1f} min elapsed, "
              f"~{el / b * (len(todo) - b) / 60:5.1f} min left ", end="", flush=True)
    print("\r" + " " * 78, end="\r")

    full = torch.cat(chunks)
    assert len(full) == len(images), f"got {len(full)} adversarial images, want {len(images)}"
    bpda[key] = full
    bpda.pop(part_key, None)                       # partial no longer needed
    torch.save(bpda, bpda_path)
    return full


# ============================================================ Step 5's detector, rebuilt
def rebuild_step5_detector(clip_model, data, eps_list):
    """Exactly Step 5's recipe: same seed, same half/half split, FGSM-only training.

    Returns the fitted detector, the feature dict, and the test-half indices.
    """
    print("Rebuilding Step 5's detector (same seed, same split, FGSM-only training) ...")
    feats = {"clean": extract_features(clip_model, data["clean"])}
    for att in ["FGSM", "PGD"]:
        for e in eps_list:
            key = f"{att}_{e}"
            print(f"  features for {key} ...")
            feats[key] = extract_features(clip_model, data[key])

    n = len(data["clean"])
    rng = np.random.default_rng(config.SEED)          # same seed as Step 5
    order = rng.permutation(n)
    tr, te = order[: n // 2], order[n // 2:]

    X_train = np.concatenate([feats["clean"][tr]] + [feats[f"FGSM_{e}"][tr] for e in eps_list])
    y_train = np.concatenate([np.zeros(len(tr))] + [np.ones(len(tr))] * len(eps_list))
    detector = make_pipeline(StandardScaler(),
                             LogisticRegression(class_weight="balanced", max_iter=5000))
    detector.fit(X_train, y_train)
    return detector, feats, te


def load_oblivious(out_dir):
    """Table E's JPEG-defended accuracy under the ordinary (defence-unaware) PGD.

    Read from Table E's own CSV rather than hardcoded, so the side-by-side column in
    Table F cannot silently keep an older run's numbers.
    """
    te = pd.read_csv(out_dir / "table_e_jpeg_defense.csv").set_index("Images")
    return {round(e * 255): float(te.loc[f"PGD {round(e * 255)}/255", "JPEG q75 %"])
            for e in config.EPSILONS}


def load_step5_fpr(out_dir):
    """Step 5's false-positive rate, for the check that this script rebuilt the
    same detector. Every row of Table C carries the same figure."""
    tc = pd.read_csv(out_dir / "table_c_attack_detector.csv")
    return float(tc["False-positive rate %"].iloc[0])


def main():
    torch.manual_seed(config.SEED)
    out_dir = Path(config.RESULTS_DIR)
    adv_file = out_dir / "clip_adv_images.pt"
    if not adv_file.exists():
        raise SystemExit(f"{adv_file} not found -- run step4_attacks.py first.")

    TABLE_E_OBLIVIOUS = load_oblivious(out_dir)
    step5_fpr = load_step5_fpr(out_dir)

    data = torch.load(adv_file)
    images, labels = data["clean"], data["labels"]
    eps_list = [round(e * 255) for e in config.EPSILONS]

    clip_model = load_clip_detector()                 # undefended, as Step 5 used
    defended = JPEGDefendedCLIP(clip_model).to(DEVICE).eval()

    print("Device:", DEVICE, "| batch size:", config.BATCH_SIZE)
    print(f"BPDA PGD: {STRONG_STEPS} steps, alpha = eps/4, fp32, JPEG q{JPEG_QUALITY}, batch {ATTACK_BATCH}")
    print(f"Images: {len(images)}\n")

    # ---- stage 1: the adaptive attack, resumable ----
    bpda_path = out_dir / BPDA_FILE
    bpda = torch.load(bpda_path) if bpda_path.exists() else {"labels": labels}
    for eps in config.EPSILONS:
        e = round(eps * 255)
        key = f"BPDA_{e}"
        if key in bpda:
            print(f"[{key}] already done -> skipping")
            continue
        print(f"=== adaptive PGD, eps {e}/255 ===")
        t0 = time.time()
        run_adaptive_pgd(defended, images, labels, eps, f"BPDA {e}/255",
                         bpda, key, bpda_path)
        print(f"  done in {(time.time() - t0) / 60:.1f} min -> saved {key}")

    # ---- stage 2: did the defence hold? ----
    print("\nEvaluating the defence against the adaptive attack ...")
    rows = []
    for eps in config.EPSILONS:
        e = round(eps * 255)
        adv = bpda[f"BPDA_{e}"]
        defended_acc = accuracy(defended, adv, labels)     # JPEG + CLIP (the defence)
        bare_acc = accuracy(clip_model, adv, labels)       # CLIP alone, for reference
        max_change = (adv - images).abs().max().item() * 255
        rows.append({
            "eps": f"{e}/255",
            "CLIP+JPEG, oblivious PGD % (Table E)": TABLE_E_OBLIVIOUS[e],
            "CLIP+JPEG, adaptive BPDA PGD %": round(defended_acc, 2),
            "CLIP alone, adaptive images %": round(bare_acc, 2),
            "max pixel change /255": round(max_change, 2),
        })
        print(f"  eps {e}/255: defence {TABLE_E_OBLIVIOUS[e]:.2f}% (oblivious) "
              f"-> {defended_acc:.2f}% (adaptive)")

    # ---- stage 3: does Step 5's detector still fire? ----
    print()
    detector, feats, te = rebuild_step5_detector(clip_model, data, eps_list)
    clean_scores = detector.predict_proba(feats["clean"][te])[:, 1]
    fpr = float(np.mean(clean_scores > 0.5) * 100)
    print(f"  detector false-positive rate on clean images: {fpr:.1f}%  "
          f"(Step 5 reported {step5_fpr:.1f}%)")

    for row, eps in zip(rows, config.EPSILONS):
        e = round(eps * 255)
        obl = detector.predict_proba(feats[f"PGD_{e}"][te])[:, 1]
        print(f"  features for adaptive BPDA_{e} ...")
        f_ad = extract_features(clip_model, bpda[f"BPDA_{e}"])
        ad = detector.predict_proba(f_ad[te])[:, 1]
        row["Detector on oblivious PGD %"] = round(float(np.mean(obl > 0.5) * 100), 1)
        row["Detector on adaptive PGD %"] = round(float(np.mean(ad > 0.5) * 100), 1)

    table = pd.DataFrame(rows)
    print(f"\nTABLE F -- adaptive (BPDA) attack vs the JPEG defence, {len(images)} images\n")
    print(table.to_string(index=False))

    out = out_dir / "table_f_adaptive_attack.csv"
    table.to_csv(out, index=False)
    print("\nSaved ->", out)
    print(f"detector false-positive rate (clean): {fpr:.1f}%")

    # ---- the verdict, in plain words ----
    print("\n" + "-" * 78)
    worst = table["CLIP+JPEG, adaptive BPDA PGD %"].min()
    det_obl = table["Detector on oblivious PGD %"].mean()
    det_ad = table["Detector on adaptive PGD %"].mean()
    print(f"DEFENCE: adaptive PGD drives CLIP+JPEG down to {worst:.2f}% in the worst case,")
    print(f"         versus {min(TABLE_E_OBLIVIOUS.values()):.2f}% for the oblivious attack.")
    print(f"DETECTOR: average detection {det_obl:.1f}% (oblivious) -> {det_ad:.1f}% (adaptive).")
    if det_ad < 50:
        print("         The detector LOSES most of its power -> the shared point of")
        print("         failure is REAL: one adaptive attacker defeats defence AND detector.")
    else:
        print("         The detector still fires on most adaptive images -> the detector")
        print("         survives even though the defence does not.")
    print("-" * 78)


if __name__ == "__main__":
    main()
