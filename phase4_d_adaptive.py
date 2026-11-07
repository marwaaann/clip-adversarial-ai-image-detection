"""
PHASE 4d -- attacking the DETECTOR, not just the classifier.

Everything in Tables K to M4 measured the detector against attackers who did not
know it existed. That is the easy case and it flatters the detector. The honest
question is what happens when the attacker knows exactly what the detector
measures and sets out to beat it too. Two attacks, from opposite ends of the
effort scale.

  (1) PRE-COMPRESS AT q75. Free, gradient-free, needs no access to anything.
      Table M2 found the blind spot: a CIFAKE image re-saved at JPEG q75 has a
      median cos_jpeg75 of EXACTLY 0.000000 and a false-alarm rate BELOW that of
      pristine PNGs. JPEG is close to idempotent, so an image that has already
      been through q75 barely moves when the detector re-saves it at q75 -- and
      four of v2's eleven features are built on that movement. So: run ordinary
      PGD, then save the result at q75 before handing it over. The open question
      is whether the attack survives its own compression, because the same
      quantisation that hides the attack from the detector also damages it.
      This attack leaves the eps-ball, which the table reports rather than hides.

  (2) BPDA PGD. The full white-box case: the attacker has the classifier AND the
      detector and climbs both at once, maximising

          cross_entropy(classifier(x), y)  -  weight * detector_logit(x)

      with the weight swept over three values so the trade-off is visible rather
      than tuned. The detector score is differentiated end to end: through the
      logistic regression, through the standardiser, through both CLIP passes
      (the original image and the transformed one), and through the transforms
      themselves. Blur and downscale-upscale are genuinely differentiable, so
      those gradients are exact. JPEG is not, so it is handled with BPDA --
      straight-through, x + (jpeg(x) - x).detach() -- which is the standard way
      and the strongest honest approximation available.

      The detector's LOGIT is used, not its probability. A probability pinned at
      1.0 has a vanishing gradient, so attacking it would understate the
      attacker and overstate the detector.

Targets: v1 (4 features, for comparison), v2-LR (the main detector) and v3 (the
processing-robust option). An attack is built separately against each, because a
detector-aware attack is specific to the detector it was aimed at.

Output: results/table_n_adaptive.csv  (+ table_n_q75.csv, table_n_bpda.csv)

Run:  python phase4_d_adaptive.py --probe     measure, estimate, do nothing else
      python phase4_d_adaptive.py             the full table
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

import config
import phase4_common as p4
from check_detector_fpr import held_out_mask
from models import DEVICE
from phase4_features_v2 import (BLUR_KERNEL, BLUR_SIGMA, FEATURE_NAMES_V2,
                                RESIZE_TO, extract_features_v2)
from step5_attack_detector import jpeg_resave

MAX_HOURS = 2.0
TARGET_FPR = 0.0159                   # v1's measured rate on pristine held-out images
STEPS = config.PGD_STEPS              # 10, the same budget every other PGD here used
# The detector-term sweep, re-centred after a measurement. v2-LR's logit is
# extremely steep in its inputs -- d(logit)/d(cos_jpeg75) is +79.8 and the total
# across the eleven features is 125 -- while a cross-entropy gradient is O(1).
# So the first sweep, 1/5/20, put all three points in the same regime: the
# attacker abandoned the classifier entirely to hide from the detector, and
# weight 1.0 at eps 2/255 left classifier accuracy at 91.4% where plain PGD
# reaches 0.0%. A flat line is not a trade-off, so the sweep moves down two
# decades. 1.0 is kept as the detector-dominated end, and its one computed
# attack set is reused from the checkpoint.
WEIGHTS = [0.01, 0.1, 1.0]

# The full grid -- 3 detectors x 3 weights x 3 eps x 1,000 images -- measured at
# 8.2 hours on a cool GPU, and this machine has been running 3x slower than
# that, so it was costed and cut rather than started. The cut keeps both sweeps
# the experiment needs and spends the budget on the detector the project ships:
# BPDA is aimed only at v2-LR, on 500 of the 1,000 held-out images. Little is
# lost on the scoring side, because every attack set is scored against all three
# detectors anyway, which is what shows whether a v2-aimed attack transfers.
TARGETS = ["v1", "v2-LR", "v3"]       # scored on every attack
BPDA_TARGETS = ["v2-LR"]              # aimed at, which is what costs GPU time
N_BPDA = 500
ATTACK_BS = 16                        # measured: 0.76 img/s, 2.83 GB peak; 24 spills
ADV_D_FILE = p4.PHASE4 / "adaptive_adv.pt"


class Deadline(Exception):
    """The time budget ran out part-way through an attack set."""


def check_deadline(deadline, where=""):
    """Raised from inside the batch loop, not just between sets.

    Table N overran its 2.0h guard by 36 minutes, because the only check ran
    before a set STARTED: the last set cleared the check at 1.91h and then took
    40 minutes of its own. Checking per batch bounds the overrun by one batch
    instead of by one whole attack set.
    """
    if deadline is not None and time.time() > deadline:
        raise Deadline(f"time budget reached during {where}")

# which of the five image variants each v2 feature column needs
COL_VARIANT = {0: None, 1: "orig", 2: "orig", 3: "jpeg75", 4: "jpeg75",
               5: "blur", 6: "resize", 7: "jpeg75", 8: "jpeg50",
               9: "blur", 10: "resize"}


# ===================================================== the detector, in torch
class TorchDetector:
    """A fitted StandardScaler + LogisticRegression, re-expressed so it can be
    differentiated. Checked against the sklearn original before it is used."""

    def __init__(self, name):
        b = joblib.load(p4.PHASE4 / f"detector_{name}.joblib")
        self.name = name
        self.pipeline = b["pipeline"]
        self.cols = list(b["columns"])
        sc, lr = b["pipeline"][0], b["pipeline"][-1]
        t = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=DEVICE)
        self.mu, self.sd = t(sc.mean_), t(sc.scale_)
        self.w, self.bias = t(lr.coef_[0]), float(lr.intercept_[0])

    def logit_torch(self, feats11):
        """feats11: (N,11) differentiable tensor -> (N,) detector logit."""
        f = feats11[:, self.cols]
        return (((f - self.mu) / self.sd) * self.w).sum(1) + self.bias

    def score_numpy(self, X11):
        return self.pipeline.predict_proba(X11[:, self.cols])[:, 1]

    def variants_needed(self):
        return {COL_VARIANT[c] for c in self.cols} - {None, "orig"}


# ============================================== differentiable v2 features
def hf_ratio_torch(images):
    """step5's high_freq_ratio, on the GPU and differentiable."""
    gray = images.mean(dim=1)
    spectrum = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2, -1)).abs() ** 2
    h, w = gray.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h, device=images.device),
                            torch.arange(w, device=images.device), indexing="ij")
    dist = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2).float().sqrt()
    high = dist > h / 4
    return spectrum[:, high].sum(1) / spectrum.sum(dim=(-2, -1))


def st_jpeg(x, quality):
    """Straight-through JPEG: exact value forwards, identity gradient backwards."""
    j = jpeg_resave(x.detach().cpu(), quality=quality).to(x.device)
    return x + (j - x).detach()


def downscale_upscale_torch(x):
    small = F.interpolate(x, size=(RESIZE_TO, RESIZE_TO), mode="bilinear",
                          align_corners=False)
    return F.interpolate(small, size=x.shape[-2:], mode="bilinear",
                         align_corners=False).clamp(0, 1)


def _pass(model, images):
    emb = model.encoder(images)
    return emb, model.mlp((emb - model.fmean) / model.fscale).float()


def features_v2_torch(model, x, want=None):
    """The 11 v2 features as a differentiable (N,11) tensor.

    want is the set of variants actually needed; the rest are left at zero,
    which is safe because the detector reading them never looks at those columns.
    The original image's logits come back too: the attacker needs them for the
    classifier loss, and recomputing that CLIP pass would cost a sixth of the run.
    """
    want = want or {"jpeg75", "jpeg50", "blur", "resize"}
    build = {"jpeg75": lambda: st_jpeg(x, 75), "jpeg50": lambda: st_jpeg(x, 50),
             "blur": lambda: gaussian_blur(x, BLUR_KERNEL, BLUR_SIGMA),
             "resize": lambda: downscale_upscale_torch(x)}

    emb, lg = {}, {}
    emb["orig"], lg["orig"] = _pass(model, x)
    for k in sorted(want):
        emb[k], lg[k] = _pass(model, build[k]())

    p = F.softmax(lg["orig"], dim=1)
    p_real, z = p[:, 1], lg["orig"][:, 1] - lg["orig"][:, 0]
    zero = torch.zeros_like(p_real)
    col = {"hf_ratio": hf_ratio_torch(x), "confidence": p.max(1).values,
           "entropy": -(p * p.clamp_min(1e-12).log()).sum(1)}

    def prob_change(k):
        return (p_real - F.softmax(lg[k], dim=1)[:, 1]).abs() if k in lg else zero

    col["jpeg_change"] = prob_change("jpeg75")
    col["blur_change"] = prob_change("blur")
    col["resize_change"] = prob_change("resize")
    col["jpeg_change_logit"] = ((z - (lg["jpeg75"][:, 1] - lg["jpeg75"][:, 0])).abs()
                                if "jpeg75" in lg else zero)
    for k in ("jpeg75", "jpeg50", "blur", "resize"):
        col[f"cos_{k}"] = (1.0 - F.cosine_similarity(emb["orig"], emb[k], dim=1)
                           if k in emb else zero)
    return torch.stack([col[n] for n in FEATURE_NAMES_V2], dim=1), lg["orig"]


# ===================================================== the adaptive attack
def bpda_pgd(model, det, images, labels, eps, weight, steps=STEPS, bs=ATTACK_BS,
             label="", report_every=10, deadline=None):
    """PGD that climbs the classifier's loss and descends the detector's logit."""
    alpha, want = eps / 4, det.variants_needed()
    out, t0 = [], time.time()
    for i in range(0, len(images), bs):
        check_deadline(deadline, f"{label} at image {i}/{len(images)}")
        x0 = images[i:i + bs].to(DEVICE)
        y = labels[i:i + bs].to(DEVICE)
        x = (x0 + torch.empty_like(x0).uniform_(-eps, eps)).clamp(0, 1).detach()
        for _ in range(steps):
            x.requires_grad_(True)
            feats, logits = features_v2_torch(model, x, want=want)
            loss = (F.cross_entropy(logits, y)
                    - weight * det.logit_torch(feats).mean())
            g = torch.autograd.grad(loss, x)[0]
            x = (x.detach() + alpha * g.sign())
            x = torch.min(torch.max(x, x0 - eps), x0 + eps).clamp(0, 1)
        out.append(x.detach().cpu())
        done = i + len(x0)
        if done % (bs * report_every) == 0 or done >= len(images):
            rate = done / (time.time() - t0)
            print(f"    {label} {done}/{len(images)}  {rate:.2f} img/s  "
                  f"~{(len(images) - done) / rate / 60:.1f} min left", flush=True)
    return torch.cat(out)


# ===================================================== reporting helpers
@torch.no_grad()
def predict(model, images, bs=128):
    out = []
    for i in range(0, len(images), bs):
        out.append(model(images[i:i + bs].to(DEVICE)).argmax(1).cpu())
    return torch.cat(out).numpy()


def linf(adv, clean):
    return float((adv - clean).abs().amax().item()) * 255


def row(name, target, eps, adv, clean, labels, was_right, dets, thr, feats=None):
    """One Table N row: did it beat the classifier, the detector, or both?"""
    X = extract_features_v2(model_g, adv, bs=128, label="") if feats is None else feats
    pred = predict(model_g, adv)
    wrong = pred != labels.numpy()
    r = {"Attack": name, "Aimed at": target, "eps": f"{round(eps * 255)}/255",
         "Classifier accuracy %": round(float((~wrong).mean() * 100), 2),
         "Max pixel change /255": round(linf(adv, clean), 2)}
    for dn, det in dets.items():
        s = det.score_numpy(X)
        for tn, t in (("0.5", 0.5), ("matched", thr[dn])):
            flagged = s > t
            both = wrong & ~flagged & was_right
            r[f"{dn} detection @{tn} %"] = round(float(flagged.mean() * 100), 2)
            r[f"{dn} fools BOTH @{tn} %"] = round(
                float(both.sum() / max(was_right.sum(), 1) * 100), 2)
    return r, X


# ===================================================== main
model_g = None


def main(probe=False, q75_only=False):
    global model_g
    t_start = time.time()
    res = Path(config.RESULTS_DIR)
    model_g = p4.load_mlp_classifier()

    store = torch.load(p4.ADV_FILE)
    clean_all, labels_all = store["clean"], store["labels"]
    _, te = p4.detector_split(len(clean_all))
    clean, labels = clean_all[te], labels_all[te]
    was_right = predict(model_g, clean) == labels.numpy()
    print(f"{len(clean)} held-out images, classifier correct on "
          f"{was_right.sum()} of them")

    dets = {n: TorchDetector(n) for n in TARGETS}

    # ---- the torch features must equal the numpy features, or nothing below means anything
    chk = clean[:32]
    with torch.no_grad():
        a = features_v2_torch(model_g, chk.to(DEVICE))[0].cpu().numpy()
    b = extract_features_v2(model_g, chk, bs=32, label="")
    gap = np.abs(a - b).max(0)
    print(f"torch-vs-numpy feature check: worst column gap {gap.max():.2e} "
          f"({FEATURE_NAMES_V2[int(gap.argmax())]})")
    assert gap.max() < 1e-3, f"differentiable features disagree with the real ones: {gap}"

    # ---- matched thresholds, on the same pristine reference every table used
    d20 = np.load(p4.PHASE4 / "features_v2_clean20k.npz")
    kept, _ = held_out_mask(len(d20["X"]))
    ref = d20["X"][kept]
    thr = {n: float(np.quantile(d.score_numpy(ref), 1 - TARGET_FPR))
           for n, d in dets.items()}
    for n in TARGETS:
        s = dets[n].score_numpy(ref)
        print(f"  {n}: @0.5 FPR {100 * np.mean(s > 0.5):.2f}%, "
              f"matched threshold {thr[n]:.4f}")

    # ================================================ probe
    if probe:
        n = 16
        print("")
        t0 = time.time()
        jpeg_resave(torch.stack([store["PGD_2"][te][i] for i in range(200)]), 75)
        print(f"probe: JPEG q75 re-save  {200 / (time.time() - t0):.0f} img/s")
        for name in TARGETS:
            t0 = time.time()
            bpda_pgd(model_g, dets[name], clean[:n], labels[:n], 4 / 255, 5.0,
                     bs=ATTACK_BS, label=f"probe {name}", report_every=1)
            r = n / (time.time() - t0)
            runs = len(WEIGHTS) * len(config.EPSILONS)
            print(f"probe: BPDA vs {name:6s} {r:.2f} img/s  -> 1000 images = "
                  f"{1000 / r / 60:.1f} min  x{runs} runs = {runs * 1000 / r / 3600:.2f} h")
        print(f"\nprobe total {(time.time() - t_start) / 60:.1f} min")
        return

    # ================================================ attack 1: pre-compress at q75
    print("\n=== attack 1: ordinary PGD, then saved at JPEG q75 ===")
    q75_csv = res / "table_n_q75.csv"
    reuse_q75 = q75_csv.exists() and not q75_only
    if reuse_q75:
        print(f"  reusing the measured part 1 in {q75_csv.name}")
    rows_q75 = []
    for eps in ([] if reuse_q75 else config.EPSILONS):
        e = round(eps * 255)
        adv = store[f"PGD_{e}"][te]
        base, _ = row(f"PGD (baseline, no evasion)", "-", eps, adv, clean, labels,
                      was_right, dets, thr, feats=np.load(p4.PHASE4
                                                          / "features_v2.npz")[f"PGD_{e}"])
        rows_q75.append(base)
        adv75 = jpeg_resave(adv, quality=75)
        r, _ = row("PGD then JPEG q75", "all (gradient-free)", eps, adv75, clean,
                   labels, was_right, dets, thr)
        rows_q75.append(r)
        print(f"  eps {e}/255 done ({(time.time() - t_start) / 60:.1f} min elapsed)")
    t_q75 = pd.read_csv(q75_csv) if reuse_q75 else pd.DataFrame(rows_q75)
    if not reuse_q75:
        t_q75.to_csv(q75_csv, index=False)
    if q75_only:
        print("")
        print("TABLE N, part 1 -- the gradient-free q75 evasion")
        print(t_q75.to_string(index=False))
        print("Saved ->", res / "table_n_q75.csv")
        print(f"Total time: {(time.time() - t_start) / 60:.1f} min")
        return

    # ================================================ attack 2: BPDA PGD
    print("")
    print(f"=== attack 2: BPDA PGD aimed at {BPDA_TARGETS}, "
          f"{N_BPDA} of the {len(clean)} held-out images ===")
    # the held-out half is already a random permutation, so its first N are an
    # unbiased sample of it
    clean, labels, was_right = clean[:N_BPDA], labels[:N_BPDA], was_right[:N_BPDA]
    print(f"  classifier correct on {was_right.sum()} of these {N_BPDA}")
    done = dict(torch.load(ADV_D_FILE)) if ADV_D_FILE.exists() else {}
    rows_bpda = []
    for target in BPDA_TARGETS:
        for w in WEIGHTS:
            for eps in config.EPSILONS:
                e = round(eps * 255)
                key = f"{target}_w{w}_{e}"
                if key not in done:
                    try:
                        done[key] = bpda_pgd(model_g, dets[target], clean, labels,
                                             eps, w, label=key,
                                             deadline=t_start + MAX_HOURS * 3600)
                    except Deadline as d:
                        torch.save(done, ADV_D_FILE)
                        raise SystemExit(
                            f"STOPPED at the {MAX_HOURS}h guard ({d}). "
                            f"{len(done)} complete attack sets saved to "
                            f"{ADV_D_FILE.name}; rerun to carry on from there.")
                    torch.save(done, ADV_D_FILE)
                r, _ = row(f"BPDA PGD (weight {w:g})", target, eps, done[key], clean,
                           labels, was_right, dets, thr)
                rows_bpda.append(r)
                print(f"  {key}: acc {r['Classifier accuracy %']}%, "
                      f"fools both @0.5 {r[f'{target} fools BOTH @0.5 %']}%  "
                      f"({(time.time() - t_start) / 60:.1f} min elapsed)", flush=True)
    t_bpda = pd.DataFrame(rows_bpda)
    t_bpda.to_csv(res / "table_n_bpda.csv", index=False)

    table = pd.concat([t_q75, t_bpda], ignore_index=True)
    table.to_csv(res / "table_n_adaptive.csv", index=False)
    print("\nTABLE N -- detector-aware attacks")
    print(table.to_string(index=False))
    print(f"\nSaved -> {res / 'table_n_adaptive.csv'}")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--q75-only", action="store_true")
    a = ap.parse_args()
    main(probe=a.probe, q75_only=a.q75_only)
