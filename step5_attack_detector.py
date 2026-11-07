"""
STEP 5 -- A learned detector that says "this image was attacked".

Minor project problem: the pixel-variation test compared the attacked image
with the CLEAN original. In real life you never have the clean original.
This detector looks at ONE image only.

For every image we measure 4 simple numbers (features):
  1. hf_ratio      - share of the image's energy in HIGH frequencies (FFT).
                     Attack noise is fine-grained, so it adds high-frequency energy.
  2. confidence    - how sure the CLIP detector is (max softmax probability).
  3. entropy       - how "confused" the detector is (0 = certain).
  4. jpeg_change   - how much the detector's REAL-probability moves after a
                     mild JPEG re-save. Attack noise is fragile; JPEG
                     partly destroys it, so attacked images change a lot.

Then a Logistic Regression learns: clean (0) vs attacked (1).

Key experiment: train ONLY on FGSM images, then test on PGD images it never
saw. Does the detector generalise to a stronger, unseen attack?

Output: results/table_c_attack_detector.csv

Run:  python step5_attack_detector.py   (needs Step 4's clip_adv_images.pt)
Works on whatever subset Step 4 attacked (ATTACK_SUBSET_SIZE images).
"""
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from models import DEVICE, load_clip_detector

FEATURE_NAMES = ["hf_ratio", "confidence", "entropy", "jpeg_change"]


# ------------------------------------------------------------ feature helpers
def high_freq_ratio(images):
    """images: (N,3,32,32) in [0,1]  ->  (N,) share of energy outside the low-frequency centre."""
    gray = images.mean(dim=1)                                   # (N,32,32)
    spectrum = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2, -1)).abs() ** 2
    h, w = gray.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    dist = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2).float().sqrt()
    high = dist > h / 4                                         # outer ring = high frequencies
    return (spectrum[:, high].sum(1) / spectrum.sum(dim=(-2, -1))).numpy()


def jpeg_resave(images, quality=75):
    """Save each image as JPEG in memory and load it back."""
    out = []
    for img in images:
        arr = (img.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        back = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255
        out.append(torch.from_numpy(back).permute(2, 0, 1))
    return torch.stack(out)


@torch.no_grad()
def probabilities(model, images):
    probs = []
    for i in range(0, len(images), config.BATCH_SIZE):
        logits = model(images[i:i + config.BATCH_SIZE].to(DEVICE))
        probs.append(F.softmax(logits, dim=1).cpu())
    return torch.cat(probs)                                     # (N,2): [P(FAKE), P(REAL)]


def extract_features(model, images):
    p = probabilities(model, images)
    p_jpeg = probabilities(model, jpeg_resave(images))
    confidence = p.max(1).values
    entropy = -(p * p.clamp_min(1e-12).log()).sum(1)
    jpeg_change = (p[:, 1] - p_jpeg[:, 1]).abs()
    return np.stack([high_freq_ratio(images), confidence.numpy(),
                     entropy.numpy(), jpeg_change.numpy()], axis=1)


# ------------------------------------------------------------ main
def main():
    data = torch.load(Path(config.RESULTS_DIR) / "clip_adv_images.pt")
    model = load_clip_detector()
    eps_list = [round(e * 255) for e in config.EPSILONS]

    print("Computing features for clean images ...")
    feats = {"clean": extract_features(model, data["clean"])}
    for att in ["FGSM", "PGD"]:
        for e in eps_list:
            key = f"{att}_{e}"
            print(f"Computing features for {key} ...")
            feats[key] = extract_features(model, data[key])

    # split Step 4's attacked subset in half: one half trains the detector, one half tests it
    n = len(data["clean"])
    rng = np.random.default_rng(config.SEED)
    order = rng.permutation(n)
    tr, te = order[: n // 2], order[n // 2:]

    # TRAIN: clean (label 0) vs FGSM at all epsilons (label 1). No PGD at all.
    X_train = np.concatenate([feats["clean"][tr]] + [feats[f"FGSM_{e}"][tr] for e in eps_list])
    y_train = np.concatenate([np.zeros(len(tr))] + [np.ones(len(tr))] * len(eps_list))
    detector = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
    detector.fit(X_train, y_train)

    # save the fitted detector so the demo app (app.py) can reuse it without retraining
    detector_file = Path(config.RESULTS_DIR) / "attack_detector.joblib"
    joblib.dump(detector, detector_file)
    print("Saved detector ->", detector_file)

    # false-positive rate: clean test images wrongly flagged as attacked
    clean_scores = detector.predict_proba(feats["clean"][te])[:, 1]
    fpr = np.mean(clean_scores > 0.5) * 100

    rows = []
    for att in ["FGSM", "PGD"]:
        for e in eps_list:
            adv_scores = detector.predict_proba(feats[f"{att}_{e}"][te])[:, 1]
            detection = np.mean(adv_scores > 0.5) * 100
            auroc = roc_auc_score(np.r_[np.zeros(len(te)), np.ones(len(te))], np.r_[clean_scores, adv_scores])
            rows.append({"Test attack": f"{att} {e}/255",
                         "Seen in training?": "yes" if att == "FGSM" else "NO (unseen)",
                         "Detection rate %": detection, "False-positive rate %": fpr, "AUROC": auroc})

    table = pd.DataFrame(rows).round(3)
    print("\nTABLE C -- attack detector (trained on clean vs FGSM only)\n")
    print(table.to_string(index=False))

    coefs = detector[-1].coef_[0]
    print("\nWhat the detector relies on (bigger |weight| = more important):")
    for name, c in sorted(zip(FEATURE_NAMES, coefs), key=lambda t: -abs(t[1])):
        print(f"  {name:12s} {c:+.3f}")

    out = Path(config.RESULTS_DIR) / "table_c_attack_detector.csv"
    table.to_csv(out, index=False)
    print("\nSaved ->", out)


if __name__ == "__main__":
    main()
