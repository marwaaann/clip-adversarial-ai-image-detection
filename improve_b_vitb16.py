"""
PHASE 3b -- Does a finer-patch CLIP backbone help? ViT-B/16 instead of ViT-B/32.

ViT-B/32 cuts a 224x224 image into a 7x7 grid of patches. ViT-B/16 uses a 14x14
grid, so it sees four times as many patches and keeps finer spatial detail. The
report's standing hypothesis for several weak results is that the 7x7 grid is
too coarse for 32x32 source images; this is the direct test of it.

The activation matters here for the same reason it did for ViT-B/32: the OpenAI
weights were trained with QuickGELU, so the arch string must be
"ViT-B-16-quickgelu". Loading "ViT-B-16" with pretrained="openai" would repeat
exactly the bug this project already had to correct once.

The test set is never used to choose anything; the head is selected on the same
10,000-image validation split as Phase 3a.

Outputs:
    results/phase3/clip_features_b16.npz    the embeddings (~250 MB, gitignored)
    results/phase3/pred_b16_logreg.npz      test predictions, linear probe
    results/phase3/pred_b16_mlp.npz         test predictions, MLP head
    results/phase3/b_vitb16_search.csv      the validation search

Run:  python improve_b_vitb16.py            (~15-35 min on a 4 GB GPU)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import config
import improve_common as ic
from improve_a_mlp_head import GRID, build_mlp, train_one
from models import DEVICE, load_clip_encoder, load_split, make_loader

ARCH = "ViT-B-16-quickgelu"          # NOT "ViT-B-16": see the note above
PRETRAINED = "openai"
# ViT-B/16 holds 4x the patch tokens of B/32, so the batch that fits is smaller.
# Measured peak at this size is 0.71 GB, well inside the 4 GB card.
FEATURE_BATCH = 64
FEATURES_FILE = "clip_features_b16.npz"


@torch.no_grad()
def extract(encoder, dataset, name):
    """CLIP embeddings for one split. fp16 autocast, returned as float32.

    Same recipe as Step 2, so the two backbones are compared like with like.
    """
    loader = make_loader(dataset, batch_size=FEATURE_BATCH)
    feats, labels = [], []
    use_amp = DEVICE.type == "cuda"
    done, t0 = 0, time.time()
    for images, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            f = encoder(images.to(DEVICE))
        feats.append(f.float().cpu().numpy())
        labels.append(y.numpy())
        done += len(y)
        if done % (FEATURE_BATCH * 40) == 0:
            rate = done / (time.time() - t0)
            left = (len(dataset) - done) / rate / 60
            print(f"\r  {name}: {done}/{len(dataset)}  {rate:.0f} img/s, "
                  f"~{left:.1f} min left   ", end="", flush=True)
    dt = time.time() - t0
    print(f"\r  {name}: {done} images in {dt / 60:.1f} min "
          f"({done / dt:.0f} img/s)            ")
    return np.concatenate(feats), np.concatenate(labels)


def build_features():
    out = Path(config.RESULTS_DIR) / "phase3" / FEATURES_FILE
    if out.exists():
        print(f"{out} already exists -- reusing it (delete it to re-extract).")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {ARCH} ({PRETRAINED}) ...")
    encoder = load_clip_encoder(ARCH, PRETRAINED)
    print("Device:", DEVICE, "| feature batch size:", FEATURE_BATCH)

    X_train, y_train = extract(encoder, load_split("train"), "train")
    X_test, y_test = extract(encoder, load_split("test"), "test ")

    np.savez(out, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
    print(f"Saved -> {out}  ({out.stat().st_size / 1e6:.0f} MB)")
    return out


def main():
    t_start = time.time()
    build_features()

    f = ic.load_features(f"phase3/{FEATURES_FILE}")
    print(f"\nFeatures: train {f['X_tr'].shape}, val {f['X_va'].shape}, "
          f"test {f['X_te'].shape}")

    scaler = StandardScaler().fit(f["X_tr"])
    Xtr_np, Xva_np, Xte_np = (scaler.transform(f[k]) for k in ("X_tr", "X_va", "X_te"))

    # ---------------------------------------------------------- linear probe
    print("\nLinear probe on ViT-B/16 features (the like-for-like comparison "
          "with Step 3):")
    lr = LogisticRegression(max_iter=5000).fit(Xtr_np, f["y_tr"])
    va_acc = ic.accuracy_pct(lr.predict(Xva_np), f["y_va"])
    print(f"  validation {va_acc:.2f}%")
    z = lr.decision_function(Xte_np)
    lr_pred = (z > 0).astype(np.int64)
    ic.summarise("CLIP B/16 + logreg", lr_pred, f["y_te"])
    ic.save_predictions("b16_logreg", lr_pred, z, f["y_te"])

    # ---------------------------------------------------------- MLP head
    Xtr = torch.tensor(Xtr_np, dtype=torch.float32, device=DEVICE)
    ytr = torch.tensor(f["y_tr"], dtype=torch.long, device=DEVICE)
    Xva = torch.tensor(Xva_np, dtype=torch.float32, device=DEVICE)
    yva = torch.tensor(f["y_va"], dtype=torch.long, device=DEVICE)
    Xte = torch.tensor(Xte_np, dtype=torch.float32, device=DEVICE)

    print(f"\nMLP head on ViT-B/16 features: searching {len(GRID)} configurations "
          f"on the validation split.")
    rows, best = [], None
    for i, cfg in enumerate(GRID, 1):
        t0 = time.time()
        acc, state, epoch = train_one(cfg, Xtr, ytr, Xva, yva)
        name = f"{'-'.join(map(str, cfg['hidden'])):9s} drop={cfg['dropout']:.1f} wd={cfg['wd']:.0e}"
        print(f"  [{i:2d}/{len(GRID)}] {name}  val {acc:.2f}%  "
              f"(epoch {epoch}, {time.time() - t0:.0f}s)")
        rows.append({"hidden": "-".join(map(str, cfg["hidden"])), "dropout": cfg["dropout"],
                     "weight_decay": cfg["wd"], "best epoch": epoch,
                     "val accuracy %": round(acc, 2)})
        if best is None or acc > best[0]:
            best = (acc, cfg, state)

    out_dir = Path(config.RESULTS_DIR) / "phase3"
    rows.append({"hidden": "logreg", "dropout": "", "weight_decay": "",
                 "best epoch": "", "val accuracy %": round(va_acc, 2)})
    pd.DataFrame(rows).sort_values("val accuracy %", ascending=False).to_csv(
        out_dir / "b_vitb16_search.csv", index=False)

    best_acc, best_cfg, best_state = best
    print(f"\nBest on validation: {best_cfg} -> {best_acc:.2f}%")

    model = build_mlp(Xtr.shape[1], best_cfg["hidden"], best_cfg["dropout"]).to(DEVICE)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(Xte).float().cpu().numpy()
    pred = logits.argmax(1)
    print("\nTEST SET (scored once):")
    ic.summarise("CLIP B/16 + MLP head", pred, f["y_te"])
    ic.save_predictions("b16_mlp", pred, logits[:, 1] - logits[:, 0], f["y_te"])

    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
