"""
PHASE 4c3 -- simulating the processing a real image has been through.

Table M2 found the cause of detector v2's 94.79% false-alarm rate on GenImage:
cos_jpeg75 does not measure whether an image was perturbed, it measures whether
a 32x32 image still holds fine detail that a JPEG q75 re-save removes. On CIFAKE,
where every image is natively 32x32 and losslessly stored, that is a perfect
proxy for "attacked". On an image that has been compressed or resampled on its
way to the detector, it is not.

The fix is to show the detector clean images that HAVE been processed, so that
"degraded" stops being evidence of an attack. This module generates that
processing. Everything happens in uint8 PIL space, because that is what really
happens to an image in transit -- a float round-trip would hide the quantisation
that is part of the effect being modelled.

Three families, plus combinations:

  jpeg        re-save at quality q. Table M2 showed v2 already survives this,
              so it is included for completeness rather than as the fix.
  downup      shrink to an intermediate size and restore. This is the family
              that matters: M2's controlled 32-24-32 test moved v2 from 0.00%
              to 2.02% and v1 from 1.59% to 21.06%.
  bigshrink   enlarge, then shrink back WITHOUT antialiasing, which leaves the
              aliasing that a large photograph downsampled to 32x32 carries.

A LIMIT WORTH STATING. GenImage's images are large photographs resized down to
32x32. CIFAKE's are natively 32x32, so the detail a real downsample would
destroy is not present to begin with and cannot be recovered. bigshrink is an
analogue of that condition, not a reproduction of it, so v3 may still fall short
on GenImage. Honest augmentation from 32x32 sources cannot do better; only a
larger-image source could.

Held out from training entirely, for testing generalisation to unseen
processing: the intermediate size 24, the Lanczos resampler, and JPEG quality 40
(below the training range).
"""
import io

import numpy as np
import torch
from PIL import Image

RESAMPLERS = {
    "nearest": Image.NEAREST,
    "bilinear": Image.BILINEAR,
    "bicubic": Image.BICUBIC,
    "lanczos": Image.LANCZOS,
}

# ---- what training may draw on ----
TRAIN_QUALITY_RANGE = (50, 96)          # 50..95 inclusive
TRAIN_MIDS = [12, 14, 16, 18, 20, 22, 26, 28]
TRAIN_RESAMPLERS = ["bilinear", "bicubic"]
TRAIN_UPS = [64, 96, 128, 192, 256]

# ---- what is held out for testing ----
HELDOUT_MID = 24
HELDOUT_RESAMPLER = "lanczos"
HELDOUT_QUALITY = 40

P_PRISTINE = 0.15                       # keep some pristine so v3 does not forget them


def _to_pil(t):
    return Image.fromarray((t.permute(1, 2, 0).numpy() * 255).round()
                           .clip(0, 255).astype(np.uint8))


def _to_tensor(im):
    a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)


def _jpeg(im, quality):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _downup(im, mid, resampler):
    f = RESAMPLERS[resampler]
    return im.resize((int(mid), int(mid)), f).resize(im.size, f)


def _bigshrink(im, up, down_resampler):
    """Enlarge smoothly, then shrink back with no antialiasing, leaving aliasing."""
    big = im.resize((int(up), int(up)), Image.BICUBIC)
    return big.resize(im.size, RESAMPLERS[down_resampler])


def apply_ops(im, ops):
    for op in ops:
        kind = op[0]
        if kind == "jpeg":
            im = _jpeg(im, op[1])
        elif kind == "downup":
            im = _downup(im, op[1], op[2])
        elif kind == "bigshrink":
            im = _bigshrink(im, op[1], op[2])
        else:
            raise ValueError(f"unknown op {kind}")
    return im


def sample_recipe(rng):
    """One random realistic processing recipe, drawn only from the training families."""
    r = rng.random()
    if r < P_PRISTINE:
        return []
    if r < 0.45:
        return [("jpeg", int(rng.integers(*TRAIN_QUALITY_RANGE)))]
    if r < 0.68:
        return [("downup", int(rng.choice(TRAIN_MIDS)),
                 str(rng.choice(TRAIN_RESAMPLERS)))]
    if r < 0.85:
        return [("bigshrink", int(rng.choice(TRAIN_UPS)),
                 str(rng.choice(TRAIN_RESAMPLERS + ["nearest"])))]
    # a combination, in the order it happens in life: resize, then compress
    return [("downup", int(rng.choice(TRAIN_MIDS)), str(rng.choice(TRAIN_RESAMPLERS))),
            ("jpeg", int(rng.integers(*TRAIN_QUALITY_RANGE)))]


def process_batch(images, rng, label="", every=2000):
    """Apply an independently drawn recipe to each image. Returns (tensor, recipes)."""
    out, recipes = [], []
    for i, t in enumerate(images):
        ops = sample_recipe(rng)
        recipes.append(ops)
        out.append(_to_tensor(apply_ops(_to_pil(t), ops)) if ops else t.clone())
        if every and (i + 1) % every == 0:
            print(f"    processed {label} {i + 1}/{len(images)}", flush=True)
    return torch.stack(out), recipes


def apply_fixed(images, ops, label="", every=5000):
    """Apply ONE fixed recipe to every image, for the held-out test conditions."""
    out = []
    for i, t in enumerate(images):
        out.append(_to_tensor(apply_ops(_to_pil(t), ops)))
        if every and (i + 1) % every == 0:
            print(f"    {label} {i + 1}/{len(images)}", flush=True)
    return torch.stack(out)


def recipe_summary(recipes):
    """Counts of which family each training image got, for the write-up."""
    from collections import Counter
    c = Counter("pristine" if not ops else "+".join(o[0] for o in ops) for ops in recipes)
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))
