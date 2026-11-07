"""
PHASE 4 shared machinery -- the new classifier, its attacked images, and the
detector's train/test split.

Phase 3f chose CLIP ViT-B/32 (QuickGELU, frozen) + MLP head as the project's
classifier, at 97.36% on the 20,000-image CIFAKE test set. The attack detector
has to be rebuilt around it, because three of its four features (confidence,
entropy, jpeg_change) are read off the classifier's own output. A detector
trained on the old linear probe's numbers does not transfer.

Everything expensive here is cached to disk and resumable. The attacked images
are saved after each attack finishes, so a run that is interrupted or throttled
part-way picks up where it stopped rather than starting again.

Nothing in this module overwrites a Step 4-8 result. New files live under
results/phase4/.

PLANNED FOR 4c. Detector v1 leans almost entirely on jpeg_change (weight 8.36),
and FGSM detection fell about 18 points when the classifier changed. The
explanation on the table is saturation: the MLP head is sharper than the old
linear probe, so its probabilities sit nearer 0 and 1 and a JPEG re-save moves
them less. Detector v2 must therefore include "jpeg_change_logit" -- the same
quantity measured on the classifier's logit margin instead of its probability,
where saturation cannot hide the movement. If that feature restores FGSM
detection, the explanation is right; if it does not, it is wrong and the
write-ups must say so.
"""
import time
from pathlib import Path

import numpy as np
import torch
import torchattacks

import config
from improve_f_attacks import StandardisedMLPHead, attack_in_batches
from models import DEVICE, load_clip_encoder, load_split

RESULTS = Path(config.RESULTS_DIR)
PHASE3 = RESULTS / "phase3"
PHASE4 = RESULTS / "phase4"
PHASE4.mkdir(parents=True, exist_ok=True)

ADV_FILE = PHASE4 / "mlp_adv_images.pt"


# ============================================================ the classifier
def load_mlp_classifier():
    """The Phase 3a MLP head on the frozen encoder, as one pixels-to-2-logits module."""
    bundle = torch.load(PHASE3 / "mlp_head.pt", map_location="cpu", weights_only=False)
    return StandardisedMLPHead(load_clip_encoder(), bundle).to(DEVICE).eval()


# ============================================================ data
def clean_subset():
    """Step 4's own 2,000 attacked images, so Phase 4 uses literally the same pictures."""
    data = torch.load(RESULTS / "clip_adv_images.pt")
    return data["clean"], data["labels"]


def clean_test_20k():
    """All 20,000 CIFAKE test images as [0,1] 32x32 tensors, for the strict FPR."""
    ds = load_split("test")
    xs = torch.stack([ds[i][0] for i in range(len(ds))])
    ys = torch.tensor(ds.targets)
    return xs, ys


def detector_split(n):
    """The same half-and-half split Step 5 used: one half trains, one half tests."""
    order = np.random.default_rng(config.SEED).permutation(n)
    return order[: n // 2], order[n // 2:]


# ============================================================ attacked images
def attack_keys(epsilons=None):
    epsilons = epsilons or config.EPSILONS
    return [f"{k}_{round(e * 255)}" for e in epsilons for k in ("FGSM", "PGD")]


def build_attack(model, kind, eps, steps=None):
    steps = steps or config.PGD_STEPS
    if kind == "FGSM":
        return torchattacks.FGSM(model, eps=eps)
    return torchattacks.PGD(model, eps=eps, alpha=eps / 4, steps=steps, random_start=True)


def generate_adv(model, images, labels, epsilons=None, path=ADV_FILE):
    """FGSM and PGD at every epsilon, saved after each one so the run can resume.

    Attacks are classifier-specific: these are generated against the MLP-head
    classifier and are NOT the images in Step 4's clip_adv_images.pt.
    """
    epsilons = epsilons or config.EPSILONS
    store = torch.load(path) if path.exists() else {}
    store["clean"], store["labels"] = images, labels

    for eps in epsilons:
        e = round(eps * 255)
        for kind in ("FGSM", "PGD"):
            key = f"{kind}_{e}"
            if key in store:
                print(f"  {key:9s} already on disk, skipped")
                continue
            t0 = time.time()
            adv = attack_in_batches(build_attack(model, kind, eps), images, labels)
            store[key] = adv
            torch.save(store, path)
            print(f"  {key:9s} done in {(time.time() - t0) / 60:.1f} min, checkpointed")
    return store


# ============================================================ feature caching
def cached_features(extract, model, tensors, path, verbose=True):
    """Compute features for {name: images}, reusing whatever is already in path.

    extract is the feature function, so the same cache helper serves detector v1
    (4 features) and v2 (the wider set) with different files.
    """
    have = dict(np.load(path)) if path.exists() else {}
    missing = [k for k in tensors if k not in have]
    for k in missing:
        t0 = time.time()
        have[k] = extract(model, tensors[k])
        np.savez(path, **have)
        if verbose:
            print(f"  features {k:9s} {len(tensors[k])} images, {time.time() - t0:.0f}s")
    if verbose and not missing:
        print(f"  features all cached in {path}")
    return {k: have[k] for k in tensors}


# ============================================================ the shipped detectors
# The operating point every Phase 4 table compares at: the false-alarm rate that
# detector v1 had on the 19,000 held-out clean images.
TARGET_FPR = 0.0159


def load_detector(name):
    """A fitted Phase 4 detector: (sklearn pipeline, the feature columns it reads)."""
    import joblib
    d = joblib.load(PHASE4 / f"detector_{name}.joblib")
    return d["pipeline"], list(d["columns"])


def matched_threshold(name):
    """The score above which detector `name` flags 1.59% of the held-out clean images.

    Computed from the cached features, exactly as Tables M-O compute it, so the app
    and the tables can never disagree about where the line is.
    """
    from check_detector_fpr import held_out_mask
    pipe, cols = load_detector(name)
    X = np.load(PHASE4 / "features_v2_clean20k.npz")["X"]
    kept, _ = held_out_mask(len(X))
    scores = pipe.predict_proba(X[kept][:, cols])[:, 1]
    return float(np.quantile(scores, 1 - TARGET_FPR))
