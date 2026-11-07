"""
PHASE 4c features -- a wider view than "did the JPEG re-save move the probability".

Detector v1 has four features and leans almost entirely on one of them:
jpeg_change carries weight 8.36 against 2.70 and 2.14 for confidence and
entropy, while hf_ratio contributes nothing at all (-0.076). That makes v1 a
single-signal detector with a single point of failure, which is both a weakness
in its own right and a narrow target for a detector-aware attacker.

Detector v2 keeps v1's four features, in v1's exact order, and adds seven more
along three lines.

  Other transforms than JPEG. If attack noise is fragile, then blurring an
  image or shrinking and re-enlarging it should disturb an attacked image's
  prediction more than a clean one's, exactly as JPEG does. blur_change and
  resize_change measure that. They matter because an attacker who has learned
  to survive JPEG has not necessarily learned to survive blur.

  The embedding, not just the prediction. cos_jpeg75, cos_jpeg50, cos_blur and
  cos_resize measure how far CLIP's 512-d embedding itself moves under each
  transform, as one minus the cosine similarity. These look underneath the
  classifier head: a perturbation that shifts the embedding a long way is
  suspicious whether or not it happens to change the final probability.

  The logit margin, not the probability. jpeg_change_logit is the SAME quantity
  as jpeg_change -- the shift caused by a JPEG q75 re-save -- measured on the
  classifier's logit margin (logit_REAL minus logit_FAKE) instead of on its
  probability. This exists to test one specific prediction, recorded in
  phase4_common.py before the experiment was run: that FGSM detection fell when
  the classifier changed because the MLP head is sharper than the old linear
  probe, so its probabilities sit nearer 0 and 1 and a re-save moves them less.
  A probability saturated at 0.9999 cannot move much however far the underlying
  logit moves. If the prediction is right, jpeg_change_logit should separate
  clean from attacked better than jpeg_change does, and should earn real weight.
  If it does not, the prediction was wrong and the write-ups must say so.

The first four columns are byte-for-byte v1, so detector v1 can be rebuilt by
slicing instead of recomputing, and phase4_c_detector_v2.py checks that slice
against the cached v1 features before trusting anything else here.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

import config
from models import DEVICE
from step5_attack_detector import high_freq_ratio, jpeg_resave

# v1's four features come first, in v1's order, so X_v2[:, :4] == X_v1.
FEATURE_NAMES_V2 = [
    "hf_ratio", "confidence", "entropy", "jpeg_change",      # v1, unchanged
    "jpeg_change_logit",                                     # the saturation test
    "blur_change", "resize_change",                          # other transforms
    "cos_jpeg75", "cos_jpeg50", "cos_blur", "cos_resize",    # embedding movement
]
V1_SLICE = slice(0, 4)

BLUR_KERNEL, BLUR_SIGMA = 3, 0.8      # mild: 32x32 images cannot take much
RESIZE_TO = 16                        # halve and restore


def _blur(images):
    return gaussian_blur(images, kernel_size=BLUR_KERNEL, sigma=BLUR_SIGMA)


def _downscale_upscale(images):
    small = F.interpolate(images, size=(RESIZE_TO, RESIZE_TO), mode="bilinear",
                          align_corners=False)
    return F.interpolate(small, size=images.shape[-2:], mode="bilinear",
                         align_corners=False).clamp(0, 1)


def variants(images):
    """The original plus the four degraded versions, all on the CPU in [0,1]."""
    return {
        "orig": images,
        "jpeg75": jpeg_resave(images, quality=75),     # the same call v1 makes
        "jpeg50": jpeg_resave(images, quality=50),
        "blur": _blur(images),
        "resize": _downscale_upscale(images),
    }


@torch.no_grad()
def _embed_and_logits(model, images):
    """One encoder pass, reused for both the embedding and the 2 logits."""
    emb = model.encoder(images.to(DEVICE))
    logits = model.mlp((emb - model.fmean) / model.fscale)
    return emb, logits.float()


def _margin(logits):
    return logits[:, 1] - logits[:, 0]


@torch.no_grad()
def extract_features_v2(model, images, bs=128, label=""):
    """The 11 v2 features for a batch of [0,1] 32x32 images.

    Five encoder passes per image rather than v1's two, so this prints progress:
    a silent loop over 46,000 images is indistinguishable from a hang, which is
    exactly how Phase 4b went wrong.
    """
    n = len(images)
    out = np.zeros((n, len(FEATURE_NAMES_V2)), dtype=np.float32)
    t0 = time.time()

    for i in range(0, n, bs):
        chunk = images[i:i + bs]
        v = variants(chunk)
        emb, lg = {}, {}
        for k, img in v.items():
            emb[k], lg[k] = _embed_and_logits(model, img)

        p = F.softmax(lg["orig"], dim=1)
        z = _margin(lg["orig"])
        p_real = p[:, 1]

        col = {
            "hf_ratio": torch.from_numpy(high_freq_ratio(chunk)).to(DEVICE),
            "confidence": p.max(1).values,
            "entropy": -(p * p.clamp_min(1e-12).log()).sum(1),
            "jpeg_change": (p_real - F.softmax(lg["jpeg75"], dim=1)[:, 1]).abs(),
            "jpeg_change_logit": (z - _margin(lg["jpeg75"])).abs(),
            "blur_change": (p_real - F.softmax(lg["blur"], dim=1)[:, 1]).abs(),
            "resize_change": (p_real - F.softmax(lg["resize"], dim=1)[:, 1]).abs(),
        }
        for t in ("jpeg75", "jpeg50", "blur", "resize"):
            col[f"cos_{t}"] = 1.0 - F.cosine_similarity(emb["orig"], emb[t], dim=1)

        block = torch.stack([col[name] for name in FEATURE_NAMES_V2], dim=1)
        out[i:i + len(chunk)] = block.float().cpu().numpy()

        done = i + len(chunk)
        if done % (bs * 4) == 0 or done == n:
            rate = done / (time.time() - t0)
            left = (n - done) / rate
            print(f"    {label} {done}/{n}  {rate:.0f} img/s  ~{left / 60:.1f} min left",
                  flush=True)

    return out


def extract_features_v2_chunked(model, images, bs=128, chunk=4000, label=""):
    """Same thing, in pieces, so 20,000 images do not all need JPEG buffers at once."""
    parts = [extract_features_v2(model, images[i:i + chunk], bs=bs,
                                 label=f"{label}[{i}:]")
             for i in range(0, len(images), chunk)]
    return np.concatenate(parts)
