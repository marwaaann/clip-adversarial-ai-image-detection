"""
PHASE 4e -- how much of Table M is the split, and how much is the detector?

Every detector number in Phase 4 comes from ONE train/test split of the 2,000
attacked images, fixed by seed 42. Table M's headline -- v2-LR at AUROC 1.000
with a 0.00% false-alarm rate -- could partly be that particular split being
kind. The only way to know is to re-split and refit, so this repeats the main
v2-LR results over three seeds and reports mean +- standard deviation.

WHAT VARIES. The seed changes which 1,000 of the 2,000 images train the detector
and which 1,000 test it. Nothing else moves: same 11 features, same logistic
regression, same clean-plus-FGSM-only training recipe, same 97.36% classifier.

A LIMIT, STATED PLAINLY. A literal re-split of all 18 attack sets is not
possible with what is on disk. FGSM and PGD were generated for all 2,000 images,
but the twelve Phase 4b sets -- BIM, MI-FGSM, APGD-CE and Square -- were only
ever generated for seed 42's held-out half, and regenerating them for the other
half cost 438 minutes the first time. So those twelve are evaluated on the
images in BOTH that seed's test half AND seed 42's held-out half. Seed 42 keeps
all 1,000; the other two keep about 500 each. The per-seed sample size is in the
table rather than hidden, and the six FGSM and PGD sets, which have no such
limit, use the full 1,000 every time.

NO LEAKAGE. The false-alarm rate is measured on the CIFAKE test images the
detector did not train on. Since the training half moves with the seed, the
excluded set moves with it too -- 20,000 minus that seed's own 1,000, recomputed
per seed rather than reusing seed 42's mask.

Output: results/table_o_seeds.csv  (+ table_o_per_seed.csv)

Run:  python phase4_e_seeds.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import phase4_common as p4
from models import DEVICE
from phase4_features_v2 import FEATURE_NAMES_V2, extract_features_v2_chunked

SEEDS = [42, 43, 44]
TARGET_FPR = 0.0159
THRESHOLD = 0.5
ATTACKS_4B = ["BIM", "MI-FGSM", "APGD-CE", "Square"]
ADV_4B = p4.PHASE4 / "mlp_adv_4b.pt"
PGD_TR_FILE = p4.PHASE4 / "features_v2_pgd_tr.npz"


def split(n, seed):
    """Seed 42 reproduces p4.detector_split exactly, so cached features still line up."""
    order = np.random.default_rng(seed).permutation(n)
    return order[: n // 2], order[n // 2:]


@torch.no_grad()
def predict(model, images, bs=128):
    out = []
    for i in range(0, len(images), bs):
        out.append(model(images[i:i + bs].to(DEVICE)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def assemble(model, t0):
    """Full 2,000-row feature matrices and success masks, plus what is available where."""
    eps_list = [round(e * 255) for e in config.EPSILONS]
    f = dict(np.load(p4.PHASE4 / "features_v2.npz"))
    tr0, te0 = split(config.ATTACK_SUBSET_SIZE, config.SEED)
    n_all = config.ATTACK_SUBSET_SIZE

    store = torch.load(p4.ADV_FILE)
    clean_imgs, labels = store["clean"], store["labels"]
    y = labels.numpy()
    was_right = predict(model, clean_imgs) == y
    print(f"  classifier right on {was_right.sum()} of {n_all} clean images")

    # PGD's train-half features were never needed before seed 43 existed
    if PGD_TR_FILE.exists():
        pgd_tr = dict(np.load(PGD_TR_FILE))
        print(f"  PGD train-half features cached")
    else:
        pgd_tr = {}
        for e in eps_list:
            pgd_tr[f"PGD_{e}_tr"] = extract_features_v2_chunked(
                model, store[f"PGD_{e}"][tr0], bs=128, label=f"PGD_{e}_tr")
            np.savez(PGD_TR_FILE, **pgd_tr)
            print(f"  PGD_{e}_tr features done ({(time.time() - t0) / 60:.1f} min)",
                  flush=True)

    X, avail, succ = {}, {}, {}

    def put_full(key, tr_part, te_part):
        a = np.zeros((n_all, len(FEATURE_NAMES_V2)), dtype=np.float32)
        a[tr0], a[te0] = tr_part, te_part
        X[key] = a
        avail[key] = np.ones(n_all, dtype=bool)

    put_full("clean", f["clean_tr"], f["clean"])
    for name in ("FGSM", "PGD"):
        for e in eps_list:
            key = f"{name}_{e}"
            tr_part = f[f"{key}_tr"] if name == "FGSM" else pgd_tr[f"{key}_tr"]
            put_full(key, tr_part, f[key])
            ok = predict(model, store[key]) == y          # all 2,000 this time
            succ[key] = was_right & ~ok
    del store

    # the twelve 4b sets exist only for seed 42's held-out half
    masks42 = np.load(p4.PHASE4 / "success_masks.npz")
    for name in ATTACKS_4B:
        for e in eps_list:
            key = f"{name}_{e}"
            a = np.zeros((n_all, len(FEATURE_NAMES_V2)), dtype=np.float32)
            a[te0] = f[key]
            X[key] = a
            m = np.zeros(n_all, dtype=bool)
            av = np.zeros(n_all, dtype=bool)
            m[te0], av[te0] = masks42[key], True
            succ[key], avail[key] = m, av
    return X, avail, succ, eps_list, tr0, te0


def main():
    t0 = time.time()
    res = Path(config.RESULTS_DIR)
    model = p4.load_mlp_classifier()
    print("assembling the 2,000-image feature matrices ...")
    X, avail, succ, eps_list, tr0, te0 = assemble(model, t0)

    clean20k = np.load(p4.PHASE4 / "features_v2_clean20k.npz")["X"]
    sub = np.load(res / "attack_subset_idx.npy")
    attack_order = ([("FGSM", e) for e in eps_list] + [("PGD", e) for e in eps_list]
                    + [(a, e) for a in ATTACKS_4B for e in eps_list])

    per_seed = []
    for seed in SEEDS:
        tr, te = split(config.ATTACK_SUBSET_SIZE, seed)
        # the false-alarm reference excludes THIS seed's training images
        keep = np.ones(len(clean20k), dtype=bool)
        keep[sub[tr]] = False
        ref = clean20k[keep]

        X_tr = np.concatenate([X["clean"][tr]] + [X[f"FGSM_{e}"][tr] for e in eps_list])
        y_tr = np.concatenate([np.zeros(len(tr))]
                              + [np.ones(len(tr))] * len(eps_list))
        det = make_pipeline(StandardScaler(),
                            LogisticRegression(class_weight="balanced", max_iter=5000))
        det.fit(X_tr, y_tr)

        s_ref = det.predict_proba(ref)[:, 1]
        matched = float(np.quantile(s_ref, 1 - TARGET_FPR))
        fpr05 = float(np.mean(s_ref > THRESHOLD) * 100)
        print(f"seed {seed}: trained on {len(X_tr)} rows; "
              f"pristine FPR@0.5 {fpr05:.2f}% on {keep.sum()} images; "
              f"matched threshold {matched:.4f}")

        for name, e in attack_order:
            key = f"{name}_{e}"
            rows = te[avail[key][te]]                     # this seed's test half only
            m = succ[key][rows]
            s = det.predict_proba(X[key][rows])[:, 1]
            per_seed.append({
                "seed": seed, "Attack": name, "eps": f"{e}/255",
                "n tested": int(len(rows)), "n successful": int(m.sum()),
                "det@0.5 %": round(float(np.mean(s[m] > THRESHOLD) * 100), 2),
                "det@matched %": round(float(np.mean(s[m] > matched) * 100), 2),
                "AUROC": round(float(roc_auc_score(
                    np.r_[np.zeros(len(s_ref)), np.ones(len(s))],
                    np.r_[s_ref, s])), 4),
                "pristine FPR@0.5 %": round(fpr05, 3),
                "pristine FPR@matched %": round(
                    float(np.mean(s_ref > matched) * 100), 3),
            })

    ps = pd.DataFrame(per_seed)
    ps.to_csv(res / "table_o_per_seed.csv", index=False)

    def agg(g, col, dp=2):
        return f"{g[col].mean():.{dp}f} +- {g[col].std(ddof=1):.{dp}f}"

    rows = []
    for (name, e), g in ps.groupby(["Attack", "eps"], sort=False):
        rows.append({"Attack": name, "eps": e,
                     "Seen in training?": "yes" if name == "FGSM" else "NO (unseen)",
                     "n tested per seed": "/".join(str(v) for v in g["n tested"]),
                     "det@0.5 %": agg(g, "det@0.5 %"),
                     "det@matched %": agg(g, "det@matched %"),
                     "AUROC": agg(g, "AUROC", 4)})
    table = pd.DataFrame(rows)

    fpr = ps.drop_duplicates("seed")
    print("")
    print("TABLE O -- v2-LR over 3 detector train/test splits (mean +- std)")
    print(table.to_string(index=False))
    print("")
    print(f"pristine false alarms @0.5     : {agg(fpr, 'pristine FPR@0.5 %', 3)} %")
    print(f"pristine false alarms @matched : {agg(fpr, 'pristine FPR@matched %', 3)} %")
    print(f"  (per seed: "
          + ", ".join(f"{r['seed']} {r['pristine FPR@0.5 %']:.3f}%"
                      for _, r in fpr.iterrows()) + ")")

    out = res / "table_o_seeds.csv"
    table.to_csv(out, index=False)
    print("")
    print("Saved ->", out, "and", res / "table_o_per_seed.csv")
    print(f"Total time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
