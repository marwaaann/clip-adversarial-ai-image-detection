"""
TABLE A -- clean accuracy of both models on the 20,000 CIFAKE test images.

Step 3 prints its accuracy but does not save a table, so this script builds one:
overall accuracy plus the per-class FAKE/REAL breakdown from each model's confusion
matrix.

The two models are measured on exactly the same images, in ImageFolder order:
  - CNN : run directly over data_cifake/test (fp32)
  - CLIP: recomputed from the saved features and the folded head, which is the Step 3
          path and therefore the number every other table reports

The CLIP features were extracted under fp16 autocast in Step 2. A full fp32 pass through
CLIP disagrees on about a dozen of the 20,000 images -- ones sitting close enough to the
decision boundary that rounding flips them -- but the accuracy is the same to two
decimals. This script cross-checks the two paths and refuses to write a table if they
drift apart by more than a rounding margin.

Output: results/table_a_clean_accuracy.csv

Run:  python make_table_a.py   (needs Step 2 and Step 3 done)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

import config
from models import DEVICE, load_clip_detector, load_cnn, load_split, make_loader


def main():
    res = Path(config.RESULTS_DIR)
    for needed in ["clip_features.npz", "clip_logreg_head.npz"]:
        if not (res / needed).exists():
            raise SystemExit(f"{res / needed} not found -- run Steps 2 and 3 first.")

    test_ds = load_split("test")
    print(f"test images: {len(test_ds)} | classes: {test_ds.class_to_idx}")

    # ---- both models over the same images, in ImageFolder order ----
    cnn, clip_model = load_cnn(), load_clip_detector()
    cnn_probs, clip_probs, ys = [], [], []
    with torch.no_grad():
        for images, y in make_loader(test_ds):
            x = images.to(DEVICE)
            cnn_probs.append(F.softmax(cnn(x), 1).cpu().numpy())
            clip_probs.append(F.softmax(clip_model(x), 1).cpu().numpy())
            ys.append(y.numpy())
    cnn_pred = np.concatenate(cnn_probs).argmax(1)
    clip_pred_fp32 = np.concatenate(clip_probs).argmax(1)
    y = np.concatenate(ys)

    # ---- CLIP the Step 3 way: saved features through the folded head ----
    feat = np.load(res / "clip_features.npz")
    head = np.load(res / "clip_logreg_head.npz")
    assert (feat["y_test"] == y).all(), "feature file and ImageFolder disagree on labels"
    z = feat["X_test"] @ head["w"] + float(head["b"])
    clip_pred = (z > 0).astype(int)                 # z > 0 -> REAL

    n_diff = int((clip_pred != clip_pred_fp32).sum())
    acc_feats = (clip_pred == y).mean() * 100
    acc_fp32 = (clip_pred_fp32 == y).mean() * 100
    print(f"\nCLIP cross-check: the Step 3 (fp16-feature) path and a full fp32 pass "
          f"disagree on {n_diff} of {len(y)} images")
    print(f"  accuracy {acc_feats:.2f}% (Step 3 path, used) vs {acc_fp32:.2f}% (fp32 pass)")
    assert abs(acc_feats - acc_fp32) < 0.05, "the two CLIP paths disagree by more than rounding"

    # ---- build the table ----
    rows = []
    for name, pred in [("CNN (minor project)", cnn_pred),
                       ("CLIP + logistic regression", clip_pred)]:
        cm = confusion_matrix(y, pred)              # rows true FAKE/REAL, cols predicted
        fake_acc = cm[0, 0] / cm[0].sum() * 100
        real_acc = cm[1, 1] / cm[1].sum() * 100
        overall = (pred == y).mean() * 100
        rows.append({
            "Model": name,
            "Overall accuracy %": round(overall, 2),
            "FAKE accuracy %": round(fake_acc, 2),
            "REAL accuracy %": round(real_acc, 2),
            "FAKE called REAL": int(cm[0, 1]),
            "REAL called FAKE": int(cm[1, 0]),
            "Test images": int(len(y)),
        })
        print(f"\n{name}")
        print("  confusion matrix (rows true FAKE/REAL, cols predicted FAKE/REAL):")
        print("   ", cm.tolist())
        print(f"  overall {overall:.2f}% | FAKE {fake_acc:.2f}% | REAL {real_acc:.2f}%")

    table = pd.DataFrame(rows)
    out = res / "table_a_clean_accuracy.csv"
    table.to_csv(out, index=False)
    print("\nTABLE A -- clean accuracy on the CIFAKE test set\n")
    print(table.to_string(index=False))
    print("\nSaved ->", out)


if __name__ == "__main__":
    main()
