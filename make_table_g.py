"""
PHASE 3e -- Table G: every improved model against the two existing baselines.

For each model this reports overall accuracy, per-class accuracy, a 95% bootstrap
confidence interval, and a McNemar exact test against both baselines:

  * the Step 3 linear probe on frozen ViT-B/32 features (94.95%), and
  * the minor project's CNN (94.53%).

Both tests are paired: they compare the two models image by image on the same
20,000 test images, which is the right test when the models are evaluated on
identical data. McNemar looks only at the images where the two disagree, and asks
whether the split between "only A right" and "only B right" is further from even
than chance would explain.

The bootstrap follows make_bootstrap_ci.py exactly -- 10,000 resamples from one
generator seeded once -- so Table G's intervals are directly comparable with
Table A's.

Nothing here re-runs a model: it reads the predictions each improve_*.py script
saved. Table G therefore cannot disagree with the scripts that produced it.

Outputs:
    results/table_g_improved_models.csv
    results/table_g_mcnemar.csv

Run:  python make_table_g.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import config
import improve_common as ic
from models import DEVICE, load_cnn, load_split

N_BOOT = 10_000
rng = np.random.default_rng(config.SEED)        # seeded once, like make_bootstrap_ci.py

# The order Table G prints. Each entry is (file stem, display name).
MODELS = [
    ("logreg_90k", "CLIP B/32 + logreg (90k train, control)"),
    ("mlp_head", "CLIP B/32 + MLP head"),
    ("b16_logreg", "CLIP B/16 + logreg"),
    ("b16_mlp", "CLIP B/16 + MLP head"),
    ("finetune", "CLIP fine-tuned (last blocks)"),
    ("ensemble", "CNN + CLIP ensemble"),
]


def ci(correct, n_boot=N_BOOT):
    """Percentile bootstrap over the test images. Returns (point, lo, hi) in %."""
    correct = np.asarray(correct, dtype=bool)
    n = len(correct)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = correct[idx].mean(axis=1) * 100
    lo, hi = np.percentile(means, [2.5, 97.5])
    return correct.mean() * 100, lo, hi


def mcnemar(ok_a, ok_b):
    """Exact McNemar. ok_* are boolean 'this model was right' arrays.

    Returns (only A right, only B right, p). The p-value is two-sided and comes
    from the binomial test on the discordant pairs, which is exact rather than
    the chi-squared approximation.
    """
    only_a = int(np.sum(ok_a & ~ok_b))
    only_b = int(np.sum(~ok_a & ok_b))
    if only_a + only_b == 0:
        return only_a, only_b, 1.0
    return only_a, only_b, binomtest(only_b, only_a + only_b, 0.5).pvalue


def cnn_test_predictions():
    """The minor project's CNN on the 20,000 test images."""
    import torch
    from torch.utils.data import DataLoader
    cnn = load_cnn()
    loader = DataLoader(load_split("test"), batch_size=256, shuffle=False, num_workers=0)
    preds, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(cnn(x.to(DEVICE)).argmax(1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(preds), np.concatenate(ys)


def main():
    phase3 = Path(config.RESULTS_DIR) / "phase3"
    base = ic.baseline_predictions()
    y = base["y"]
    probe_ok = base["probe_pred"] == y

    print("Scoring the CNN baseline on the test set ...")
    cnn_pred, y_cnn = cnn_test_predictions()
    assert np.array_equal(y_cnn, y), "CNN and feature label order differ"
    cnn_ok = cnn_pred == y

    entries = [("probe_100k", "CLIP B/32 + logreg (Step 3 baseline)", base["probe_pred"]),
               ("cnn", "CNN (minor project baseline)", cnn_pred)]
    for stem, name in MODELS:
        f = phase3 / f"pred_{stem}.npz"
        if not f.exists():
            print(f"  (skipping {name}: {f.name} not found)")
            continue
        d = np.load(f)
        assert np.array_equal(d["y"], y), f"{f.name} has a different label order"
        entries.append((stem, name, d["pred"]))

    rows, mc_rows = [], []
    print(f"\nTABLE G -- {len(entries)} models on the 20,000 CIFAKE test images\n")
    for stem, name, pred in entries:
        ok = pred == y
        point, lo, hi = ci(ok)
        fake, real = ic.per_class(pred, y)
        rows.append({
            "Model": name,
            "Overall accuracy %": round(point, 2),
            "CI low %": round(lo, 2),
            "CI high %": round(hi, 2),
            "FAKE accuracy %": round(fake, 2),
            "REAL accuracy %": round(real, 2),
            "FAKE called REAL": int(np.sum((y == 0) & ~ok)),
            "REAL called FAKE": int(np.sum((y == 1) & ~ok)),
            "Test images": int(len(y)),
        })
        print(f"  {name:44s} {point:6.2f}%  [{lo:5.2f}, {hi:5.2f}]  "
              f"FAKE {fake:5.2f}  REAL {real:5.2f}")

        for base_name, base_ok in (("Step 3 probe (94.95%)", probe_ok),
                                   ("CNN (94.53%)", cnn_ok)):
            if ok is base_ok or np.array_equal(ok, base_ok):
                continue
            only_base, only_new, p = mcnemar(base_ok, ok)
            mc_rows.append({
                "Model": name,
                "Compared with": base_name,
                "Model right, baseline wrong": only_new,
                "Baseline right, model wrong": only_base,
                "Disagreements": only_new + only_base,
                "Accuracy difference (pp)": round(
                    100 * (only_new - only_base) / len(y), 2),
                "McNemar exact p": float(f"{p:.4g}"),
            })

    out = Path(config.RESULTS_DIR)
    g = pd.DataFrame(rows)
    g.to_csv(out / "table_g_improved_models.csv", index=False)
    mc = pd.DataFrame(mc_rows)
    mc.to_csv(out / "table_g_mcnemar.csv", index=False)

    print("\nPAIRED TESTS against the two baselines\n")
    print(mc.to_string(index=False))
    print("\nSaved ->", out / "table_g_improved_models.csv")
    print("Saved ->", out / "table_g_mcnemar.csv")

    best = g.loc[g["Overall accuracy %"].idxmax()]
    print(f"\nBest by test accuracy: {best['Model']} at {best['Overall accuracy %']}%")
    print("(Which model is 'best' was decided on validation inside each script; "
          "this line just reports the outcome.)")


if __name__ == "__main__":
    main()
