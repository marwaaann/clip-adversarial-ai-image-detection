"""
The image counts behind Tables N and N2, so their rates can carry 95% confidence
intervals.

"Fools BOTH %" in Tables N and N2 is a count divided by the number of images the
classifier got RIGHT before the attack (an image it already got wrong cannot be
"fooled"). Those denominators were printed when the tables were made but never saved,
and a confidence interval needs them. This recomputes them on exactly the same images
(the first 1,000 / 500 / 80 of the held-out half), then checks that every "fools BOTH"
percentage in both tables is a whole number of images over that denominator, so the
counts are certainly the right ones.

It also writes the 95% Wilson interval of every v2-LR "fools BOTH" rate, so the
paper and the figures quote intervals that come from a file, not from hand arithmetic.

Output: results/table_n_counts.csv      the denominators
        results/table_n_wilson_ci.csv   k / n and the 95% interval of each v2-LR rate

Run:  python make_table_n_counts.py   (about 1 minute; needs phase4_d_adaptive.py and
                                       phase4_d2_orthogonal.py done)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
import phase4_common as p4
from phase4_d_adaptive import N_BPDA, predict
from phase4_d2_orthogonal import N_IMAGES as N_ORTHOGONAL

RES = Path(config.RESULTS_DIR)


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes out of n, in %. Sound at k = 0."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(centre - half, 0) * 100, min(centre + half, 1) * 100


# (table, its CSV, how many held-out images it attacked)
TABLES = [
    ("N: PGD and PGD then JPEG q75", "table_n_q75.csv", None),          # all held-out
    ("N: BPDA PGD", "table_n_bpda.csv", N_BPDA),
    ("N2: orthogonal PGD", "table_n2_orthogonal.csv", N_ORTHOGONAL),
]


def main():
    store = torch.load(p4.ADV_FILE)
    _, te = p4.detector_split(len(store["clean"]))
    clean, labels = store["clean"][te], store["labels"][te]
    was_right = predict(p4.load_mlp_classifier(), clean) == labels.numpy()

    rows, cis = [], []
    for name, csv, n in TABLES:
        n = len(clean) if n is None else n
        right = int(was_right[:n].sum())
        # every "fools BOTH" % must be k / right for a whole number k
        t = pd.read_csv(RES / csv)
        pcts = t[[c for c in t.columns if "fools BOTH" in c and c.endswith("%")]].to_numpy()
        k = np.round(pcts / 100 * right)
        assert np.allclose(np.round(k / right * 100, 2), pcts), f"{csv}: counts do not fit"
        for _, r in t.iterrows():
            for tn in ("0.5", "matched"):
                pct = r[f"v2-LR fools BOTH @{tn} %"]
                k = int(round(pct / 100 * right))
                lo, hi = wilson(k, right)
                cis.append({"CSV": csv, "Attack": r["Attack"], "eps": r["eps"],
                            "Threshold": tn, "fools BOTH, k": k, "n": right,
                            "fools BOTH %": pct, "95% CI low %": round(lo, 2),
                            "95% CI high %": round(hi, 2)})
        rows.append({"Table": name, "CSV": csv, "Images attacked": n,
                     "Classifier correct before attack": right})
        print(f"  {name:32s} {right} of {n} images correct before the attack "
              f"(all {pcts.size} 'fools BOTH' rates fit)")

    out = RES / "table_n_counts.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("\nSaved ->", out)
    out = RES / "table_n_wilson_ci.csv"
    pd.DataFrame(cis).to_csv(out, index=False)
    print("Saved ->", out)


if __name__ == "__main__":
    main()
