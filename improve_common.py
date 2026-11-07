"""
improve_common.py -- shared pieces for the Phase 3 accuracy experiments.

The one rule these experiments follow: **the test set is never used to choose
anything.** Every hyperparameter, every early-stopping decision and every
"which model is best" call is made on a validation split carved out of the
CIFAKE *training* set. The 20,000 test images are scored once per finished
model, and that score is what Table G reports.

The split is stratified (equal FAKE and REAL) and seeded, so every script here
sees exactly the same 90,000 training / 10,000 validation images.

Nothing in this file touches the existing pipeline or its result files.
"""
from pathlib import Path

import numpy as np

import config

VAL_FRACTION = 0.10          # 10,000 of the 100,000 CIFAKE training images
FEATURES_FILE = "clip_features.npz"          # Step 2's ViT-B/32 features


# ============================================================ the split
def train_val_indices(y_train, seed=config.SEED, val_fraction=VAL_FRACTION):
    """Stratified train/validation split of the CIFAKE training set.

    Returns (tr_idx, va_idx) as integer arrays into the training arrays.
    Stratified means the validation half keeps the 50/50 FAKE/REAL balance, so
    validation accuracy is comparable to test accuracy without reweighting.
    """
    rng = np.random.default_rng(seed)
    tr_parts, va_parts = [], []
    for cls in np.unique(y_train):
        idx = np.flatnonzero(y_train == cls)
        idx = rng.permutation(idx)
        n_val = int(round(len(idx) * val_fraction))
        va_parts.append(idx[:n_val])
        tr_parts.append(idx[n_val:])
    tr = np.sort(np.concatenate(tr_parts))
    va = np.sort(np.concatenate(va_parts))
    assert len(np.intersect1d(tr, va)) == 0, "train and validation overlap"
    return tr, va


def load_features(name=FEATURES_FILE):
    """Step 2's cached CLIP features, plus the seeded train/validation split."""
    d = np.load(Path(config.RESULTS_DIR) / name)
    X_train, y_train = d["X_train"], d["y_train"]
    X_test, y_test = d["X_test"], d["y_test"]
    tr, va = train_val_indices(y_train)
    return {
        "X_tr": X_train[tr], "y_tr": y_train[tr],
        "X_va": X_train[va], "y_va": y_train[va],
        "X_te": X_test, "y_te": y_test,
    }


# ============================================================ scoring
def accuracy_pct(pred, y):
    return 100.0 * float(np.mean(pred == y))


def per_class(pred, y):
    """(FAKE accuracy %, REAL accuracy %). Label order is ImageFolder's: FAKE=0, REAL=1."""
    out = []
    for cls in (0, 1):
        m = y == cls
        out.append(100.0 * float(np.mean(pred[m] == y[m])))
    return tuple(out)


def summarise(name, pred, y, extra=None):
    """One row for Table G, plus the printout."""
    fake, real = per_class(pred, y)
    row = {
        "Model": name,
        "Overall accuracy %": round(accuracy_pct(pred, y), 2),
        "FAKE accuracy %": round(fake, 2),
        "REAL accuracy %": round(real, 2),
        "FAKE called REAL": int(np.sum((y == 0) & (pred != y))),
        "REAL called FAKE": int(np.sum((y == 1) & (pred != y))),
        "Test images": int(len(y)),
    }
    if extra:
        row.update(extra)
    print(f"  {name:38s} {row['Overall accuracy %']:6.2f}%   "
          f"FAKE {fake:5.2f}%  REAL {real:5.2f}%")
    return row


def save_predictions(name, pred, score, y):
    """Keep each model's test predictions so Table G can run paired tests later
    without re-running the model."""
    out = Path(config.RESULTS_DIR) / "phase3" / f"pred_{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, pred=pred.astype(np.int64), score=np.asarray(score, dtype=np.float64),
             y=y.astype(np.int64))
    print("  saved ->", out)
    return out


# ============================================================ the baselines to beat
def baseline_predictions():
    """The existing ViT-B/32 logistic probe (94.95%) and the minor-project CNN,
    read from what the main pipeline already saved. These are the two models
    Table G runs McNemar against."""
    res = Path(config.RESULTS_DIR)
    d = np.load(res / FEATURES_FILE)
    X_te, y_te = d["X_test"], d["y_test"]
    h = np.load(res / "clip_logreg_head.npz")
    z = X_te @ h["w"].ravel() + float(h["b"])
    return {"probe_pred": (z > 0).astype(np.int64), "probe_score": z, "y": y_te}


if __name__ == "__main__":
    f = load_features()
    print("train", f["X_tr"].shape, "val", f["X_va"].shape, "test", f["X_te"].shape)
    for split in ("tr", "va", "te"):
        y = f[f"y_{split}"]
        print(f"  {split}: {len(y)} images, FAKE {int(np.sum(y == 0))}, REAL {int(np.sum(y == 1))}")
    b = baseline_predictions()
    print(f"baseline ViT-B/32 probe on test: {accuracy_pct(b['probe_pred'], b['y']):.2f}%")
