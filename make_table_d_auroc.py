"""
Threshold-free companion to Table D: AUROC per generator on GenImage.

Accuracy depends on where each model's decision threshold sits, and both
thresholds were fixed on CIFAKE. On out-of-distribution data a model that merely
leans toward predicting FAKE will appear to catch more fakes without actually
separating the classes any better. AUROC ignores the threshold, so it answers the
generalisation question directly.

Each generator is scored against ALL 3,500 real images, so the rows are
comparable. The score is the model's REAL-vs-FAKE logit difference.

Output: results/table_d_auroc.csv

Run:  python make_table_d_auroc.py   (needs Step 1 and Step 3 done)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torchvision import datasets, transforms

import config
from models import DEVICE, load_clip_detector, load_cnn, make_loader


def main():
    res = Path(config.RESULTS_DIR)
    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    ds = datasets.ImageFolder(config.GENIMAGE_DIR, transform=tf)
    print(f"GenImage images: {len(ds)} | classes: {ds.class_to_idx}")

    groups = np.array(["Real" if ds.classes[l] == "REAL"
                       else Path(p).stem.rsplit("_", 1)[0] for p, l in ds.samples])
    y = np.array(ds.targets)                       # 1 = REAL, 0 = FAKE

    # continuous "REAL-ness" score = logit(REAL) - logit(FAKE)
    scores = {}
    for name, model in [("CNN", load_cnn()), ("CLIP", load_clip_detector())]:
        out = []
        with torch.no_grad():
            for x, _ in make_loader(ds):
                lg = model(x.to(DEVICE))
                out.append((lg[:, 1] - lg[:, 0]).cpu())
        scores[name] = torch.cat(out).numpy()
        print(f"  scored {len(scores[name])} images with the {name}")

    rows = []
    for g in sorted(set(groups) - {"Real"}):
        m = (groups == g) | (groups == "Real")     # this generator vs all reals
        rows.append({"Fakes from": g, "n": int(m.sum()),
                     "CNN AUROC": round(float(roc_auc_score(y[m], scores["CNN"][m])), 3),
                     "CLIP AUROC": round(float(roc_auc_score(y[m], scores["CLIP"][m])), 3)})
    rows.append({"Fakes from": "ALL", "n": int(len(y)),
                 "CNN AUROC": round(float(roc_auc_score(y, scores["CNN"])), 3),
                 "CLIP AUROC": round(float(roc_auc_score(y, scores["CLIP"])), 3)})

    table = pd.DataFrame(rows)
    table["CLIP - CNN"] = (table["CLIP AUROC"] - table["CNN AUROC"]).round(3)

    print("\nAUROC on GenImage (1.0 = perfect separation, 0.5 = guessing)\n")
    print(table.to_string(index=False))

    out = res / "table_d_auroc.csv"
    table.to_csv(out, index=False)
    print("\nSaved ->", out)

    # cross-check against the figures already published in ALL_RESULTS.md
    all_row = table[table["Fakes from"] == "ALL"].iloc[0]
    assert abs(all_row["CNN AUROC"] - 0.569) < 0.0005, all_row["CNN AUROC"]
    assert abs(all_row["CLIP AUROC"] - 0.573) < 0.0005, all_row["CLIP AUROC"]
    print("overall AUROCs match the 0.569 / 0.573 already reported in ALL_RESULTS.md")


if __name__ == "__main__":
    main()
