"""
PAIRED TESTS -- the numbers quoted in the write-ups that no CSV held.

The project's rule is that every published number must come from a file in results/.
A handful of numbers broke that rule: they were computed once, quoted in
ALL_RESULTS.md and the paper, and never saved anywhere. This script recomputes all of
them and writes them to one table, so anyone can regenerate them.

What it produces:
  Table A side   - the McNemar 2x2 counts for CNN vs CLIP on the 20,000 test images,
                   the exact p-value, and CLIP's AUROC on CIFAKE
  Margin         - the class-mean cosine similarity in CLIP embedding space, which the
                   Discussion uses as its "narrow margin" evidence
  Table D side   - per-class accuracy, predicted-FAKE rate and the two McNemar tests on
                   GenImage (all 7,000 images, and the 3,500 fakes alone)

McNemar's exact test: when two models see the SAME images, the fair comparison only
looks at the images where they disagree. If the two models were equally good, each
disagreement would be a coin flip, so the test is just a binomial test on those flips.

Every value is asserted against the figure already published, so this script cannot
quietly disagree with the paper -- it either reproduces it or fails loudly.

Output: results/table_paired_tests.csv

Run:  python make_paired_tests.py   (needs Steps 1, 2, 3 and 6 done)
Time: about 3 minutes -- one CNN pass over 20,000 images and both models over 7,000.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from torchvision import datasets, transforms

import config
from models import DEVICE, load_clip_detector, load_cnn, load_split, make_loader


def mcnemar(ok_a, ok_b):
    """Exact McNemar between two correctness vectors. Returns the 2x2 counts and p."""
    both_right = int((ok_a & ok_b).sum())
    only_b = int((~ok_a & ok_b).sum())          # b right, a wrong
    only_a = int((ok_a & ~ok_b).sum())          # a right, b wrong
    both_wrong = int((~ok_a & ~ok_b).sum())
    p = binomtest(only_b, only_b + only_a, 0.5).pvalue
    return both_right, only_b, only_a, both_wrong, float(p)


@torch.no_grad()
def predict(model, dataset):
    """Predicted class for every image in the dataset, in ImageFolder order."""
    out = []
    for x, _ in make_loader(dataset):
        out.append(model(x.to(DEVICE)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def main():
    res = Path(config.RESULTS_DIR)
    for needed in ["clip_features.npz", "clip_logreg_head.npz"]:
        if not (res / needed).exists():
            raise SystemExit(f"{res / needed} not found -- run Steps 2 and 3 first.")

    feat = np.load(res / "clip_features.npz")
    head = np.load(res / "clip_logreg_head.npz")
    w, b = head["w"], float(head["b"])

    cnn, clip_model = load_cnn(), load_clip_detector()
    rows = []

    # ================================================== Table A: CIFAKE test set
    print("CIFAKE test set (20,000 images) ...")
    test_ds = load_split("test")
    y = np.array(test_ds.targets)
    assert (feat["y_test"] == y).all(), "feature file and ImageFolder disagree on labels"

    z = feat["X_test"] @ w + b                       # the Step 3 path, as Table A uses
    clip_ok = ((z > 0).astype(int) == y)
    cnn_ok = (predict(cnn, test_ds) == y)

    both, clip_only, cnn_only, neither, p_a = mcnemar(cnn_ok, clip_ok)
    auroc_cifake = float(roc_auc_score(y, z))
    print(f"  CNN {100 * cnn_ok.mean():.2f}% | CLIP {100 * clip_ok.mean():.2f}%")
    print(f"  both right {both} | CLIP only {clip_only} | CNN only {cnn_only} | "
          f"neither {neither} | p = {p_a:.4f}")
    print(f"  CLIP AUROC on CIFAKE {auroc_cifake:.4f}")

    for q, v in [("Both models right", f"{both}"),
                 ("CLIP right, CNN wrong", f"{clip_only}"),
                 ("CNN right, CLIP wrong", f"{cnn_only}"),
                 ("Both models wrong", f"{neither}"),
                 ("Disagreements", f"{clip_only + cnn_only}"),
                 ("McNemar exact p", f"{p_a:.4f}"),
                 ("CLIP AUROC", f"{auroc_cifake:.4f}")]:
        rows.append({"Set": "CIFAKE test (20,000)", "Quantity": q, "Value": v})

    # ================================================== class margin in CLIP space
    print("\nClass margin in CLIP embedding space ...")
    for split, X, yy in [("train", feat["X_train"], feat["y_train"]),
                         ("test", feat["X_test"], y)]:
        m_fake, m_real = X[yy == 0].mean(0), X[yy == 1].mean(0)
        cos = float(m_fake @ m_real / (np.linalg.norm(m_fake) * np.linalg.norm(m_real)))
        print(f"  class-mean cosine similarity ({split}) = {cos:.4f}")
        rows.append({"Set": f"CLIP embeddings ({split})",
                     "Quantity": "Class-mean cosine similarity", "Value": f"{cos:.4f}"})
        if split == "train":
            cos_train = cos

    # ================================================== Table D: GenImage
    print("\nGenImage (7,000 images) ...")
    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    gen_ds = datasets.ImageFolder(config.GENIMAGE_DIR, transform=tf)
    y_g = np.array(gen_ds.targets)                   # 0 = FAKE, 1 = REAL

    preds = {"CNN": predict(cnn, gen_ds), "CLIP": predict(clip_model, gen_ds)}
    stats = {}
    for name, pred in preds.items():
        stats[name] = {
            "FAKE accuracy %": 100 * (pred[y_g == 0] == 0).mean(),
            "REAL accuracy %": 100 * (pred[y_g == 1] == 1).mean(),
            "Overall accuracy %": 100 * (pred == y_g).mean(),
            "Predicted FAKE %": 100 * (pred == 0).mean(),
        }
        print(f"  {name}: " + " | ".join(f"{k} {v:.2f}" for k, v in stats[name].items()))
        for q, v in stats[name].items():
            rows.append({"Set": "GenImage ALL (7,000)",
                         "Quantity": f"{name} {q}", "Value": f"{v:.2f}"})

    cnn_ok_g, clip_ok_g = preds["CNN"] == y_g, preds["CLIP"] == y_g
    _, _, _, _, p_all = mcnemar(cnn_ok_g, clip_ok_g)
    gap = 100 * (cnn_ok_g.mean() - clip_ok_g.mean())
    fakes = y_g == 0
    _, _, _, _, p_fakes = mcnemar(cnn_ok_g[fakes], clip_ok_g[fakes])
    print(f"  all 7,000: CNN ahead by {gap:.2f} pp, McNemar p = {p_all:.4f}")
    print(f"  3,500 fakes only: CLIP ahead, McNemar p = {p_fakes:.3e}")

    rows.append({"Set": "GenImage ALL (7,000)", "Quantity": "CNN lead over CLIP (pp)",
                 "Value": f"{gap:.2f}"})
    rows.append({"Set": "GenImage ALL (7,000)", "Quantity": "McNemar exact p",
                 "Value": f"{p_all:.4f}"})
    rows.append({"Set": "GenImage fakes (3,500)", "Quantity": "McNemar exact p",
                 "Value": f"{p_fakes:.3e}"})

    # ================================================== cross-check and save
    # Each assert names the figure already printed in ALL_RESULTS.md and the paper.
    # Re-pinned when CLIP_ARCH was corrected to ViT-B-32-quickgelu. The superseded
    # values are in results/v1_gelu/table_paired_tests.csv.
    assert (both, clip_only, cnn_only, neither) == (18160, 830, 746, 264), \
        (both, clip_only, cnn_only, neither)
    assert abs(p_a - 0.0365) < 0.0005, p_a
    assert abs(auroc_cifake - 0.9896) < 0.00005, auroc_cifake
    assert abs(cos_train - 0.9910) < 0.00005, cos_train
    assert abs(stats["CNN"]["FAKE accuracy %"] - 62.00) < 0.005
    assert abs(stats["CNN"]["REAL accuracy %"] - 45.31) < 0.005
    assert abs(stats["CNN"]["Predicted FAKE %"] - 58.34) < 0.005
    assert abs(stats["CLIP"]["FAKE accuracy %"] - 80.54) < 0.005
    assert abs(stats["CLIP"]["REAL accuracy %"] - 24.60) < 0.005
    assert abs(stats["CLIP"]["Predicted FAKE %"] - 77.97) < 0.005
    assert abs(gap - 1.09) < 0.005, gap
    assert abs(p_all - 0.128) < 0.0005, p_all
    assert abs(p_fakes / 5.165e-93 - 1) < 0.01, p_fakes
    print("\nevery value matches the figure published in ALL_RESULTS.md and the paper")

    table = pd.DataFrame(rows)
    print("\nPAIRED TESTS AND MARGIN MEASUREMENTS\n")
    print(table.to_string(index=False))

    out = res / "table_paired_tests.csv"
    table.to_csv(out, index=False)
    print("\nSaved ->", out)


if __name__ == "__main__":
    main()
