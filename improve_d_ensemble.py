"""
PHASE 3d -- Combine the CNN and CLIP, which fail on different images.

Table A's paired counts are the motivation: only 264 of 20,000 test images are
wrong for both models, while 1,576 are wrong for exactly one. Two classifiers
that make different mistakes can usually be combined into one that makes fewer.

The combination is a weighted sum of the two models' scores,

    z = (1 - w) * z_cnn_normalised + w * z_clip_normalised

with each score standardised first (they are on different scales, so adding
them raw would let whichever has the larger spread dominate).

A CAVEAT THAT SHAPES THIS WHOLE SCRIPT. The validation split is carved out of
the CIFAKE *training* set, which is exactly the data the minor project's CNN was
trained on. The CLIP heads never see those 10,000 images, but the CNN has
already fitted them, and it shows: the CNN scores about 97% on validation
against 94.53% on test. Choosing the blend weight on validation would therefore
be choosing it against an inflated CNN, and would tend to over-weight the CNN.

So this script reports two numbers and treats the second as the real one:

  * "tuned"  -- w chosen on validation, which is contaminated as described.
  * "fixed"  -- w = 0.5, an equal blend decided in advance of seeing any data.
                Nothing is fitted, so nothing can leak. This is the headline.

Which CLIP variant to pair with is chosen on that head's own validation
accuracy, which is clean, because the heads never saw the split.

Outputs:
    results/phase3/pred_ensemble.npz        test predictions, fixed w = 0.5
    results/phase3/pred_ensemble_tuned.npz  test predictions, validation-tuned w
    results/phase3/d_ensemble_search.csv    every pairing and weight considered

Run:  python improve_d_ensemble.py          (~5 min)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

import config
import improve_common as ic
from improve_a_mlp_head import build_mlp, train_one
from models import DEVICE, load_cnn, load_split

WEIGHTS = np.round(np.arange(0.0, 1.001, 0.05), 3)      # the grid for w


# ============================================================ score providers
@torch.no_grad()
def cnn_scores(indices_val, batch=256):
    """REAL-minus-FAKE score from the minor project's CNN, on validation and test."""
    cnn = load_cnn()
    out = {}
    for split, ds, idx in (("va", load_split("train"), indices_val),
                           ("te", load_split("test"), None)):
        d = Subset(ds, idx.tolist()) if idx is not None else ds
        loader = DataLoader(d, batch_size=batch, shuffle=False, num_workers=0)
        s, ys = [], []
        for x, y in loader:
            logits = cnn(x.to(DEVICE)).float()
            s.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
            ys.append(y.numpy())
        out[split] = (np.concatenate(s), np.concatenate(ys))
        print(f"  CNN on {split}: {len(out[split][0])} images")
    return out


def head_scores(features_file, head, label):
    """Validation and test scores for one frozen-feature CLIP head.

    Recomputed rather than loaded, because Phases 3a and 3b saved test scores
    only and the ensemble weight has to be chosen on validation.
    """
    f = ic.load_features(features_file)
    scaler = StandardScaler().fit(f["X_tr"])
    Xtr, Xva, Xte = (scaler.transform(f[k]) for k in ("X_tr", "X_va", "X_te"))

    if head == "logreg":
        clf = LogisticRegression(max_iter=5000).fit(Xtr, f["y_tr"])
        return clf.decision_function(Xva), clf.decision_function(Xte), f

    # the MLP configuration the matching search picked, re-trained with the same seed
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    ty = lambda a: torch.tensor(a, dtype=torch.long, device=DEVICE)
    _, state, _ = train_one(head, t(Xtr), ty(f["y_tr"]), t(Xva), ty(f["y_va"]))
    model = build_mlp(Xtr.shape[1], head["hidden"], head["dropout"]).to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        lv = model(t(Xva)).float().cpu().numpy()
        lt = model(t(Xte)).float().cpu().numpy()
    return lv[:, 1] - lv[:, 0], lt[:, 1] - lt[:, 0], f


def best_config(search_csv):
    """Read back the winning MLP configuration from a Phase 3 search file."""
    df = pd.read_csv(Path(config.RESULTS_DIR) / "phase3" / search_csv)
    df = df[df["hidden"].astype(str) != "logreg"]
    row = df.sort_values("val accuracy %", ascending=False).iloc[0]
    return {"hidden": tuple(int(h) for h in str(row["hidden"]).split("-")),
            "dropout": float(row["dropout"]), "wd": float(row["weight_decay"])}


# ============================================================ the ensemble
def standardise(v, ref):
    """z-score v using ref's mean and spread, so the two models' scores are commensurate."""
    mu, sd = float(np.mean(ref)), float(np.std(ref)) or 1.0
    return (v - mu) / sd


def search_weight(cnn_va, clip_va, y_va):
    """Pick w on validation only. Returns (best w, its validation accuracy)."""
    a = standardise(cnn_va, cnn_va)
    b = standardise(clip_va, clip_va)
    best = (None, -1.0)
    rows = []
    for w in WEIGHTS:
        acc = ic.accuracy_pct(((1 - w) * a + w * b > 0).astype(np.int64), y_va)
        rows.append((float(w), acc))
        if acc > best[1]:
            best = (float(w), acc)
    return best[0], best[1], rows


def main():
    t_start = time.time()
    phase3 = Path(config.RESULTS_DIR) / "phase3"

    y_train = np.array(load_split("train").targets)
    _, va_idx = ic.train_val_indices(y_train)

    print("Scoring the CNN baseline ...")
    cnn = cnn_scores(va_idx)
    cnn_va, y_va = cnn["va"]
    cnn_te, y_te = cnn["te"]
    cnn_va_acc = ic.accuracy_pct((cnn_va > 0).astype(int), y_va)
    cnn_te_acc = ic.accuracy_pct((cnn_te > 0).astype(int), y_te)
    print(f"  CNN validation {cnn_va_acc:.2f}%  test {cnn_te_acc:.2f}%")
    print(f"  NOTE: that {cnn_va_acc - cnn_te_acc:+.2f}-point gap is contamination, not skill.")
    print("  The CNN was trained on the CIFAKE train split that validation is carved from,")
    print("  so the blend weight is reported both tuned (biased) and fixed at 0.5 (clean).")

    # every CLIP variant Phase 3 has produced, as (label, features file, head)
    candidates = [("B/32 logreg", ic.FEATURES_FILE, "logreg")]
    if (phase3 / "a_mlp_head_search.csv").exists():
        candidates.append(("B/32 MLP", ic.FEATURES_FILE, best_config("a_mlp_head_search.csv")))
    if (phase3 / "clip_features_b16.npz").exists():
        candidates.append(("B/16 logreg", f"phase3/clip_features_b16.npz", "logreg"))
        if (phase3 / "b_vitb16_search.csv").exists():
            candidates.append(("B/16 MLP", "phase3/clip_features_b16.npz",
                               best_config("b_vitb16_search.csv")))

    rows, best_overall = [], None
    for label, ffile, head in candidates:
        print(f"\nPairing CNN with {label} ...")
        clip_va, clip_te, f = head_scores(ffile, head, label)
        assert np.array_equal(f["y_va"], y_va), "validation label order differs"
        assert np.array_equal(f["y_te"], y_te), "test label order differs"

        solo_va = ic.accuracy_pct((clip_va > 0).astype(np.int64), y_va)
        w, w_va_acc, grid = search_weight(cnn_va, clip_va, y_va)
        print(f"  {label} alone on validation: {solo_va:.2f}%")
        print(f"  best weight w={w:.2f} (w=0 is CNN only, w=1 is CLIP only) "
              f"-> validation {w_va_acc:.2f}%")

        # apply the validation-chosen weight to the test set, standardising the
        # test scores with their own statistics (no validation leakage either way)
        z = (1 - w) * standardise(cnn_te, cnn_va) + w * standardise(clip_te, clip_va)
        pred = (z > 0).astype(np.int64)
        test_acc = ic.accuracy_pct(pred, y_te)
        print(f"  test {test_acc:.2f}%")

        for ww, acc in grid:
            rows.append({"CLIP variant": label, "weight w": ww,
                         "val accuracy %": round(acc, 2)})
        # The leak-free variant: an equal blend, with no parameter fitted at all.
        # The standardising constants come from the VALIDATION scores, not the test
        # scores. Using test statistics would touch the test set (no labels, but
        # still), and would not define a fixed function f(x) -- which Phase 3f needs,
        # because an attack has to differentiate through something that does not
        # change with the batch.
        z_fixed = (0.5 * standardise(cnn_te, cnn_va)
                   + 0.5 * standardise(clip_te, clip_va))
        pred_fixed = (z_fixed > 0).astype(np.int64)
        print(f"  fixed w=0.50 (nothing tuned): test "
              f"{ic.accuracy_pct(pred_fixed, y_te):.2f}%")

        # Pairing is selected on the CLIP head's OWN validation accuracy, which
        # that head never trained on, so this choice is clean even though the
        # weight search above is not.
        if best_overall is None or solo_va > best_overall[0]:
            best_overall = (solo_va, label, w, pred, z, test_acc, pred_fixed, z_fixed)
            clip_va_best = clip_va

    pd.DataFrame(rows).to_csv(phase3 / "d_ensemble_search.csv", index=False)
    print("\nWeight search saved ->", phase3 / "d_ensemble_search.csv")

    solo_va, label, w, pred, z, test_acc, pred_fixed, z_fixed = best_overall
    # the constants Phase 3f needs to rebuild this ensemble as a differentiable model
    np.savez(phase3 / "ensemble_constants.npz",
             cnn_mu=float(np.mean(cnn_va)), cnn_sd=float(np.std(cnn_va)),
             clip_mu=float(np.mean(clip_va_best)), clip_sd=float(np.std(clip_va_best)),
             w=0.5, clip_variant=label)
    print("  constants ->", phase3 / "ensemble_constants.npz")
    print(f"\nCLIP variant chosen on its own (clean) validation accuracy: "
          f"{label} at {solo_va:.2f}%")
    print("\nTEST SET (scored once each):")
    print("  headline -- nothing tuned:")
    ic.summarise(f"CNN + {label} ensemble (w=0.50 fixed)", pred_fixed, y_te)
    ic.save_predictions("ensemble", pred_fixed, z_fixed, y_te)
    print(f"  for comparison -- w={w:.2f} tuned on the contaminated validation split,")
    print("  reported only so the size of the contamination stays visible:")
    ic.summarise(f"CNN + {label} ensemble (w={w:.2f} tuned)", pred, y_te)
    ic.save_predictions("ensemble_tuned", pred, z, y_te)

    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
