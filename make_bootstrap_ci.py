"""
95% bootstrap confidence intervals for the headline accuracies in Tables A and D.

An accuracy measured on a finite test set is an estimate. The bootstrap asks: if we had
drawn a different sample of the same size, how much would the number move? It resamples
the per-image correct/wrong vector with replacement 10,000 times and reports the middle
95% of the resulting accuracies.

IMPORTANT -- the order of the calls matters. One generator is seeded once with
config.SEED and then used for every resample in sequence, so changing the order of the
models or the generators below changes the intervals. The order is:
    Table A: CNN, CLIP                       (10,000 resamples each)
    Table D: CNN ALL, CLIP ALL               (10,000 resamples each)
    Table D per generator, Real first, then alphabetically; CNN then CLIP (4,000 each)

Point estimates are re-derived here and asserted against the published tables, so the
intervals can never end up annotating a number that has drifted.

Output: results/bootstrap_ci.csv

Run:  python make_bootstrap_ci.py   (needs Steps 2, 3 and 6, and make_table_a.py)
Note: the Table A resample matrix is about 1.6 GB of RAM at its peak.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

import config
from models import DEVICE, load_clip_detector, load_cnn, load_split, make_loader

N_BOOT = 10_000
N_BOOT_PER_GENERATOR = 4_000

rng = np.random.default_rng(config.SEED)        # seeded ONCE; see the note above


def ci(correct, n_boot=N_BOOT):
    """Percentile bootstrap CI for the mean of a 0/1 vector, in percent."""
    correct = np.asarray(correct, dtype=np.float64)
    n = len(correct)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = correct[idx].mean(axis=1) * 100
    lo, hi = np.percentile(means, [2.5, 97.5])
    return correct.mean() * 100, lo, hi


def main():
    res = Path(config.RESULTS_DIR)
    rows = []

    # ------------------------------------------------ Table A: CIFAKE test set
    print("Table A -- CIFAKE test set")
    test_ds = load_split("test")
    cnn, clip_model = load_cnn(), load_clip_detector()

    cnn_probs, ys = [], []
    with torch.no_grad():
        for images, y in make_loader(test_ds):
            cnn_probs.append(F.softmax(cnn(images.to(DEVICE)), 1).cpu().numpy())
            ys.append(y.numpy())
    y_a = np.concatenate(ys)
    cnn_ok_a = (np.concatenate(cnn_probs).argmax(1) == y_a)

    # CLIP the Step 3 way, so it matches Table A
    feat = np.load(res / "clip_features.npz")
    head = np.load(res / "clip_logreg_head.npz")
    clip_ok_a = (((feat["X_test"] @ head["w"] + float(head["b"])) > 0).astype(int) == y_a)

    for name, ok in [("CNN (minor project)", cnn_ok_a),
                     ("CLIP + logistic regression", clip_ok_a)]:
        pt, lo, hi = ci(ok)
        rows.append({"Table": "A", "Set": "CIFAKE test", "Images": len(ok), "Model": name,
                     "Accuracy %": round(pt, 2), "CI low %": round(lo, 2),
                     "CI high %": round(hi, 2)})
        print(f"  {name:28s} {pt:6.2f}%  [{lo:.2f}, {hi:.2f}]")

    a_csv = pd.read_csv(res / "table_a_clean_accuracy.csv")
    assert abs(rows[0]["Accuracy %"] - a_csv.iloc[0]["Overall accuracy %"]) < 0.005
    assert abs(rows[1]["Accuracy %"] - a_csv.iloc[1]["Overall accuracy %"]) < 0.005
    print("  point estimates match table_a_clean_accuracy.csv")

    # ------------------------------------------------ Table D: GenImage
    print("\nTable D -- GenImage")
    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    ds = datasets.ImageFolder(config.GENIMAGE_DIR, transform=tf)
    groups = np.array(["Real" if ds.classes[l] == "REAL" else Path(p).stem.rsplit("_", 1)[0]
                       for p, l in ds.samples])
    y_d = np.array(ds.targets)

    preds = {}
    for mname, model in [("CNN (minor project)", cnn),
                         ("CLIP + logistic regression", clip_model)]:
        out = []
        with torch.no_grad():
            for x, _ in make_loader(ds):
                out.append(model(x.to(DEVICE)).argmax(1).cpu())
        preds[mname] = torch.cat(out).numpy()

    d_csv = pd.read_csv(res / "table_d_genimage.csv")
    for mname, pred in preds.items():
        ok = (pred == y_d)
        pt, lo, hi = ci(ok)
        rows.append({"Table": "D", "Set": "GenImage ALL", "Images": len(ok), "Model": mname,
                     "Accuracy %": round(pt, 2), "CI low %": round(lo, 2),
                     "CI high %": round(hi, 2)})
        print(f"  {mname:28s} ALL  {pt:6.2f}%  [{lo:.2f}, {hi:.2f}]")
        col = "CNN (minor) acc %" if mname.startswith("CNN") else "CLIP + LogReg acc %"
        assert abs(pt - d_csv.query("Images == 'ALL'").iloc[0][col]) < 0.005
    print("  point estimates match table_d_genimage.csv\n")

    for g in sorted(set(groups), key=lambda s: (s != "Real", s)):
        m = groups == g
        line = f"  {g:12s} (n={int(m.sum())})"
        for mname, pred in preds.items():
            pt, lo, hi = ci((pred == y_d)[m], n_boot=N_BOOT_PER_GENERATOR)
            rows.append({"Table": "D", "Set": g, "Images": int(m.sum()), "Model": mname,
                         "Accuracy %": round(pt, 2), "CI low %": round(lo, 2),
                         "CI high %": round(hi, 2)})
            line += f" | {mname.split()[0]:4s} {pt:5.2f} [{lo:5.2f}, {hi:5.2f}]"
        print(line)

    out = res / "bootstrap_ci.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("\nSaved ->", out)
    print("\nPer-generator intervals rest on only 500 images each, so they are about "
          "+/-4 points wide:\ndifferences smaller than that should not be interpreted.")


if __name__ == "__main__":
    main()
