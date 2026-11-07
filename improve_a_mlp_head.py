"""
PHASE 3a -- Does a small MLP head beat the linear probe on the same features?

The baseline (Step 3) is logistic regression on frozen ViT-B/32 features: 513
parameters, 94.95% on the test set. This script asks whether the features carry
information a *linear* classifier cannot reach, by fitting a small multi-layer
perceptron on exactly the same 512 numbers.

Nothing new is encoded: this reuses results/clip_features.npz, so it is cheap.

The test set is never consulted. Every architecture, dropout value, weight decay
and stopping epoch is chosen on a 10,000-image validation split carved out of the
CIFAKE training set (improve_common.py). The winning configuration is scored on
the test set exactly once, at the end.

Because the MLP trains on 90,000 images where the Step 3 probe trained on all
100,000, the script also fits a logistic regression on the same 90,000 as a
control. Without it we could not tell an MLP gain from a training-set-size loss.

Outputs:
    results/phase3/pred_mlp_head.npz        test predictions and scores
    results/phase3/pred_logreg_90k.npz      the control
    results/phase3/a_mlp_head_search.csv    the full validation search

Run:  python improve_a_mlp_head.py          (~5-10 min on a 4 GB GPU)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import config
import improve_common as ic
from models import DEVICE

EPOCHS = 80
PATIENCE = 10          # stop when validation accuracy has not improved for this many epochs
BATCH = 1024

# The search grid. Deliberately small: with 90,000 training images and 512
# features there is not much room for an elaborate architecture, and every extra
# configuration is another chance to overfit the validation split.
GRID = [
    {"hidden": h, "dropout": d, "wd": w}
    for h in [(256,), (512,), (1024,), (512, 256)]
    for d in [0.0, 0.3]
    for w in [1e-4, 1e-2]
]


def build_mlp(in_dim, hidden, dropout):
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, 2))
    return nn.Sequential(*layers)


def train_one(cfg, Xtr, ytr, Xva, yva, seed=config.SEED, verbose=False):
    """Train one configuration, early-stopping on validation accuracy.

    Returns (best validation accuracy, the state dict at that epoch, epoch number).
    """
    torch.manual_seed(seed)
    model = build_mlp(Xtr.shape[1], cfg["hidden"], cfg["dropout"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    lossf = nn.CrossEntropyLoss()
    n = len(Xtr)

    best_acc, best_state, best_epoch, since = -1.0, None, -1, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            lossf(model(Xtr[b]), ytr[b]).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            acc = (model(Xva).argmax(1) == yva).float().mean().item() * 100
        if acc > best_acc + 1e-9:
            best_acc, best_epoch, since = acc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= PATIENCE:
                break
        if verbose and epoch % 10 == 0:
            print(f"      epoch {epoch:3d}  val {acc:.2f}%")
    return best_acc, best_state, best_epoch


def main():
    t_start = time.time()
    f = ic.load_features()

    # Standardise on the TRAINING split only. Fitting the scaler on train+val
    # would leak validation statistics into training.
    scaler = StandardScaler().fit(f["X_tr"])
    Xtr_np, Xva_np, Xte_np = (scaler.transform(f[k]) for k in ("X_tr", "X_va", "X_te"))

    # 90,000 x 512 floats is 184 MB, so everything lives on the GPU and an epoch
    # costs no host-device copies.
    Xtr = torch.tensor(Xtr_np, dtype=torch.float32, device=DEVICE)
    ytr = torch.tensor(f["y_tr"], dtype=torch.long, device=DEVICE)
    Xva = torch.tensor(Xva_np, dtype=torch.float32, device=DEVICE)
    yva = torch.tensor(f["y_va"], dtype=torch.long, device=DEVICE)
    Xte = torch.tensor(Xte_np, dtype=torch.float32, device=DEVICE)

    print(f"Device: {DEVICE} | train {len(Xtr)} | val {len(Xva)} | test {len(Xte)}")
    print(f"Searching {len(GRID)} configurations, early stopping on validation accuracy.\n")

    rows, best = [], None
    for i, cfg in enumerate(GRID, 1):
        t0 = time.time()
        acc, state, epoch = train_one(cfg, Xtr, ytr, Xva, yva)
        dt = time.time() - t0
        name = f"{'-'.join(map(str, cfg['hidden'])):9s} drop={cfg['dropout']:.1f} wd={cfg['wd']:.0e}"
        print(f"  [{i:2d}/{len(GRID)}] {name}  val {acc:.2f}%  (epoch {epoch}, {dt:.0f}s)")
        rows.append({"hidden": "-".join(map(str, cfg["hidden"])), "dropout": cfg["dropout"],
                     "weight_decay": cfg["wd"], "best epoch": epoch,
                     "val accuracy %": round(acc, 2), "seconds": round(dt, 1)})
        if best is None or acc > best[0]:
            best = (acc, cfg, state)

    search = pd.DataFrame(rows).sort_values("val accuracy %", ascending=False)
    out_dir = Path(config.RESULTS_DIR) / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    search.to_csv(out_dir / "a_mlp_head_search.csv", index=False)
    print("\nValidation search saved ->", out_dir / "a_mlp_head_search.csv")

    best_acc, best_cfg, best_state = best
    print(f"\nBest on validation: {best_cfg}  ->  {best_acc:.2f}%")

    # ---- the test set is touched here, once, with the already-chosen model ----
    model = build_mlp(Xtr.shape[1], best_cfg["hidden"], best_cfg["dropout"]).to(DEVICE)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(Xte).float().cpu().numpy()
    pred = logits.argmax(1)
    score = logits[:, 1] - logits[:, 0]          # >0 means REAL, same convention as the probe

    print("\nTEST SET (scored once, with the configuration chosen on validation)")
    ic.summarise("CLIP B/32 + MLP head", pred, f["y_te"])
    ic.save_predictions("mlp_head", pred, score, f["y_te"])

    # ---- the control: logistic regression on the same 90,000 images ----
    print("\nControl -- logistic regression on the same 90,000 training images,")
    print("so an MLP gain can be told apart from a smaller-training-set loss:")
    lr = LogisticRegression(max_iter=5000).fit(Xtr_np, f["y_tr"])
    z = lr.decision_function(Xte_np)
    lr_pred = (z > 0).astype(np.int64)
    ic.summarise("CLIP B/32 + logreg (90k train)", lr_pred, f["y_te"])
    ic.save_predictions("logreg_90k", lr_pred, z, f["y_te"])

    base = ic.baseline_predictions()
    print(f"\nFor reference, Step 3's probe trained on all 100,000: "
          f"{ic.accuracy_pct(base['probe_pred'], base['y']):.2f}%")
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
