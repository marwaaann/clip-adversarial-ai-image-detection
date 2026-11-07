"""
PHASE 4d2 -- a stronger adaptive attack, because Table N's was weak.

Table N reported that BPDA PGD never got past v2-LR: "fools BOTH" peaked at
0.21%, one image. That result came with a caveat I want to settle rather than
leave standing. The attack used 10 PGD steps, chosen to match every other PGD
in this project, while the adaptive-evaluation literature uses hundreds of steps
with restarts. A joint objective is harder to optimise than a single one, so 10
steps plausibly under-powered the attacker, and "the detector was not broken"
would then be a statement about my step budget rather than about the detector.

So: the same detector, a much stronger attacker.

  100 steps, 2 random restarts, eps 4/255 and 8/255.

AND a better objective. Table N added the two goals together and tuned a weight,
which is the formulation Bryniarski et al. ("Evading Adversarial Example
Detectors", ICLR 2022) show to be weak: the two gradients fight, and a single
weight cannot be right for every image at every step. Their Orthogonal-PGD
replaces the sum with a two-stage scheme, which is what this script implements.

  Stage 1 (20 steps): ordinary PGD on the classifier only. Get the image
          misclassified first. One CLIP pass per step, so this part is cheap.

  Stage 2 (80 steps): lower the detector's logit WITHOUT undoing stage 1. The
          detector gradient is projected orthogonal to the classifier-loss
          gradient,

              g_perp = g_d - (g_d . g_c) / (g_c . g_c) * g_c

          so to first order the step leaves the classifier loss alone and spends
          the whole step budget on hiding. Any image that is NOT currently
          misclassified takes a classifier step instead, which pulls it back.
          That is the alternating form of the rule "only take steps that do not
          undo misclassification"; it enforces the rule by correcting at the next
          step rather than by reverting the last one, which costs no extra
          forward pass. It does mean an image can sit misclassified-for-one-step
          before being pulled back, and such an iterate is never recorded,
          because recording requires misclassification at that same iterate.

WHAT THE ATTACKER KEEPS. Per image, the iterate that was misclassified with the
LOWEST detector score seen across all 100 steps and both restarts -- which is
what an attacker with restarts would really hand over, and a stronger threat
model than scoring only the final iterate. An image that never got misclassified
keeps its clean original, so it counts as a failure for the attack rather than
flattering it.

Output: results/table_n2_orthogonal.csv

Run:  python phase4_d2_orthogonal.py --probe    measure and estimate only
      python phase4_d2_orthogonal.py
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config
import phase4_common as p4
from check_detector_fpr import held_out_mask
from models import DEVICE
from phase4_d_adaptive import (ATTACK_BS, TARGET_FPR, Deadline, TorchDetector,
                               check_deadline, features_v2_torch, linf, predict)
from phase4_features_v2 import extract_features_v2

# Measured on this machine: a stage-1 step costs 75.9 ms per image and a stage-2
# step 408.0 ms, because stage 2 needs five CLIP passes and two backward passes
# to build the orthogonal projection. One image at 100 steps x 2 restarts is
# therefore 68.3 s, so the 200 images asked for would take 7.59 h across two
# epsilons -- five times the time box.
#
# Spending the box on 80 images at 8/255 beats 40 images at both epsilons. The
# reason is statistical: the interesting outcome is a null one, and a null on 40
# images bounds "fools BOTH" only at about 7.4% (95%), which is WEAKER than the
# ~0.6% bound Table N already gives from 486 images. 80 images bound it at about
# 3.7%. 8/255 is the epsilon to keep, because Table N showed it is where the
# attacker does best.
MAX_HOURS = 1.5                       # the time box, enforced per batch
N_IMAGES = 80
EPSILONS = [8 / 255]
STEPS, RESTARTS, STAGE1 = 100, 2, 20
TARGET = "v2-LR"
SCORE_ON = ["v1", "v2-LR", "v3"]
ADV_FILE = p4.PHASE4 / "orthogonal_adv.pt"


def orthogonal_pgd(model, det, images, labels, eps, steps=STEPS, restarts=RESTARTS,
                   stage1=STAGE1, bs=ATTACK_BS, label="", deadline=None,
                   report_every=2, checkpoint=None):
    """Bryniarski-style two-stage attack. Returns the attacker's best iterate.

    checkpoint, if given, is called with every finished batch concatenated, so a
    guard stop part-way through keeps the batches already paid for. This run is
    a single 80-image set, so without it a stop would discard everything.
    """
    alpha1, alpha2 = eps / 4, eps / 10
    want = det.variants_needed()
    out, t0 = [], time.time()

    for i in range(0, len(images), bs):
        check_deadline(deadline, f"{label} at image {i}/{len(images)}")
        x0 = images[i:i + bs].to(DEVICE)
        y = labels[i:i + bs].to(DEVICE)
        # an image the attack never misclassifies keeps its clean original
        best = x0.clone()
        best_logit = torch.full((len(x0),), float("inf"), device=DEVICE)

        for _ in range(restarts):
            x = (x0 + torch.empty_like(x0).uniform_(-eps, eps)).clamp(0, 1).detach()

            for t in range(steps):
                x.requires_grad_(True)
                if t < stage1:
                    # stage 1: the classifier alone, one CLIP pass
                    logits = model(x)
                    g = torch.autograd.grad(F.cross_entropy(logits, y), x)[0]
                    step = alpha1 * g.sign()
                else:
                    # stage 2: hide, along the component that leaves the
                    # classifier loss alone to first order
                    feats, logits = features_v2_torch(model, x, want=want)
                    dlogit = det.logit_torch(feats)
                    g_c = torch.autograd.grad(F.cross_entropy(logits, y), x,
                                              retain_graph=True)[0]
                    g_d = torch.autograd.grad(dlogit.sum(), x)[0]

                    gc, gd = g_c.flatten(1), g_d.flatten(1)
                    coef = (gd * gc).sum(1) / gc.pow(2).sum(1).clamp_min(1e-12)
                    g_perp = (gd - coef[:, None] * gc).view_as(g_d)

                    mis = (logits.argmax(1) != y)
                    # record what the attacker would keep: misclassified here,
                    # and quieter than anything seen so far
                    with torch.no_grad():
                        better = mis & (dlogit < best_logit)
                        if better.any():
                            best[better] = x.detach()[better]
                            best_logit[better] = dlogit.detach()[better]
                    # a misclassified image hides; one that is not, gets pulled back
                    step = torch.where(mis[:, None, None, None],
                                       -alpha2 * g_perp.sign(), alpha1 * g_c.sign())

                x = x.detach() + step
                x = torch.min(torch.max(x, x0 - eps), x0 + eps).clamp(0, 1)

        out.append(best.detach().cpu())
        if checkpoint is not None:
            checkpoint(torch.cat(out))
        done = i + len(x0)
        if done % (bs * report_every) == 0 or done >= len(images):
            rate = done / (time.time() - t0)
            print(f"    {label} {done}/{len(images)}  {rate:.3f} img/s  "
                  f"~{(len(images) - done) / rate / 60:.1f} min left", flush=True)
    return torch.cat(out)


def main(probe=False):
    t_start = time.time()
    res = Path(config.RESULTS_DIR)
    model = p4.load_mlp_classifier()
    deadline = t_start + MAX_HOURS * 3600

    store = torch.load(p4.ADV_FILE)
    _, te = p4.detector_split(len(store["clean"]))
    # the same held-out images Table N used, and its same leading slice
    clean_all, labels_all = store["clean"][te], store["labels"][te]
    clean, labels = clean_all[:N_IMAGES], labels_all[:N_IMAGES]
    was_right = predict(model, clean) == labels.numpy()
    print(f"{len(clean)} held-out images, classifier correct on {was_right.sum()}")

    dets = {n: TorchDetector(n) for n in SCORE_ON}
    d20 = np.load(p4.PHASE4 / "features_v2_clean20k.npz")
    kept, _ = held_out_mask(len(d20["X"]))
    ref = d20["X"][kept]
    thr = {n: float(np.quantile(d.score_numpy(ref), 1 - TARGET_FPR))
           for n, d in dets.items()}

    if probe:
        n = ATTACK_BS
        t0 = time.time()
        orthogonal_pgd(model, dets[TARGET], clean[:n], labels[:n], 8 / 255,
                       label="probe", report_every=1)
        rate = n / (time.time() - t0)
        runs = len(EPSILONS)
        print("")
        print(f"probe: {rate:.3f} img/s with {STEPS} steps x {RESTARTS} restarts")
        for want_n in (200, 150, 100, 80, 60):
            print(f"  {want_n:3d} images x {runs} eps = "
                  f"{runs * want_n / rate / 3600:.2f} h")
        print(f"  budget {MAX_HOURS} h fits about {int(MAX_HOURS * 3600 * rate / runs)} "
              f"images per epsilon")
        return

    done = dict(torch.load(ADV_FILE)) if ADV_FILE.exists() else {}
    rows = []
    for eps in EPSILONS:
        e = round(eps * 255)
        key, part_key = f"orth_{e}", f"orth_{e}_partial"
        if key not in done:
            got = done.get(part_key)
            start = 0 if got is None else len(got)
            if start:
                print(f"  resuming {key} from image {start}/{len(clean)}")

            def save_part(sofar, got=got, part_key=part_key):
                done[part_key] = sofar if got is None else torch.cat([got, sofar])
                torch.save(done, ADV_FILE)

            try:
                fresh = orthogonal_pgd(model, dets[TARGET], clean[start:],
                                       labels[start:], eps, label=key,
                                       deadline=deadline, checkpoint=save_part)
            except Deadline as d:
                raise SystemExit(
                    f"STOPPED at the {MAX_HOURS}h guard ({d}). "
                    f"{len(done.get(part_key, []))} of {len(clean)} images are "
                    f"saved in {ADV_FILE.name}; rerun to carry on from there.")
            done[key] = fresh if got is None else torch.cat([got, fresh])
            done.pop(part_key, None)
            torch.save(done, ADV_FILE)

        adv = done[key]
        X = extract_features_v2(model, adv, bs=128, label=f"{key} features")
        wrong = predict(model, adv) != labels.numpy()
        row = {"Attack": f"Orthogonal PGD ({STEPS} steps, {RESTARTS} restarts)",
               "Aimed at": TARGET, "eps": f"{e}/255", "n": len(adv),
               "Classifier accuracy %": round(float((~wrong).mean() * 100), 2),
               "Max pixel change /255": round(linf(adv, clean), 2)}
        for dn, det in dets.items():
            s = det.score_numpy(X)
            for tn, t in (("0.5", 0.5), ("matched", thr[dn])):
                flagged = s > t
                both = wrong & ~flagged & was_right
                row[f"{dn} detection @{tn} %"] = round(float(flagged.mean() * 100), 2)
                row[f"{dn} fools BOTH @{tn} %"] = round(
                    float(both.sum() / max(was_right.sum(), 1) * 100), 2)
                if dn == TARGET and tn == "0.5":
                    row["fools BOTH, n images"] = int(both.sum())
        rows.append(row)
        print(f"  {key}: acc {row['Classifier accuracy %']}%, "
              f"{TARGET} detection {row[f'{TARGET} detection @0.5 %']}%, "
              f"fools both {row[f'{TARGET} fools BOTH @0.5 %']}% "
              f"({row['fools BOTH, n images']} images)  "
              f"({(time.time() - t_start) / 60:.1f} min)", flush=True)

    table = pd.DataFrame(rows)
    out = res / "table_n2_orthogonal.csv"
    table.to_csv(out, index=False)
    print("")
    print("TABLE N2 -- a 100-step orthogonal adaptive attack on v2-LR")
    print(table.to_string(index=False))
    print("Saved ->", out)
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    main(probe=ap.parse_args().probe)
