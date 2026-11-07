"""
PHASE 3c -- Partial fine-tuning: unfreeze the last 1-2 transformer blocks.

Phases 3a and 3b keep CLIP completely frozen. This one lets the top of the
encoder adapt to CIFAKE while the rest stays fixed. Only the last N blocks, the
final layer norm and the output projection are trained; everything below is
frozen, which keeps both the memory and the risk of destroying the pretrained
representation down.

Three things make this fit on a 4 GB laptop GPU:
  * fp16 autocast with a gradient scaler;
  * gradient accumulation, so the effective batch is larger than the batch that
    actually fits in memory;
  * a frozen lower stack, so no gradients or optimiser state exist for most of
    the network.

Before training, the script times a few real steps and prints a projected total.
If that projection is over the budget it stops and says so rather than silently
running for hours -- pass --force to override, or --max-minutes to change it.

As everywhere in Phase 3, the test set chooses nothing: early stopping and the
"which epoch" decision come from the 10,000-image validation split.

Outputs:
    results/phase3/pred_finetune.npz        test predictions and scores
    results/phase3/c_finetune_log.csv       per-epoch train/validation curve

Run:  python improve_c_finetune.py --arch ViT-B-32-quickgelu --blocks 2
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import config
import improve_common as ic
from models import CLIP_MEAN, CLIP_STD, DEVICE, load_split


# ============================================================ the model
class FineTunedCLIP(nn.Module):
    """CLIP vision tower with only its top blocks trainable, plus a linear head.

    The head is linear on purpose: it isolates the effect of adapting the
    encoder. If an MLP head were used here, a gain could not be attributed to
    the fine-tuning rather than to the head, because Phase 3a already showed an
    MLP head alone is worth about two points.
    """

    def __init__(self, arch, pretrained, n_blocks):
        super().__init__()
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.visual = model.visual
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1))

        for p in self.visual.parameters():
            p.requires_grad_(False)

        blocks = self.visual.transformer.resblocks
        self.n_blocks = n_blocks
        trainable = []
        for blk in blocks[-n_blocks:]:
            trainable += list(blk.parameters())
        # the final norm and projection sit after the blocks and are cheap to train
        for attr in ("ln_post", "proj"):
            obj = getattr(self.visual, attr, None)
            if obj is None:
                continue
            trainable += list(obj.parameters()) if isinstance(obj, nn.Module) else [obj]
        for p in trainable:
            p.requires_grad_(True)

        dim = self.visual.output_dim if hasattr(self.visual, "output_dim") else 512
        self.head = nn.Linear(dim, 2)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.01)

        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.parameters())
        print(f"  trainable {n_train/1e6:.1f}M of {n_total/1e6:.1f}M parameters "
              f"({100*n_train/n_total:.1f}%), last {n_blocks} of {len(blocks)} blocks")

    def forward(self, x):                       # x is [0,1] pixels, 3x32x32
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        return self.head(self.visual(x))


# ============================================================ helpers
@torch.no_grad()
def evaluate(model, loader, amp=True):
    """Accuracy (%) and the REAL-minus-FAKE score for every image."""
    model.eval()
    correct, total, scores, preds, ys = 0, 0, [], [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x)
        out = out.float()
        p = out.argmax(1)
        correct += (p == y).sum().item()
        total += len(y)
        scores.append((out[:, 1] - out[:, 0]).cpu().numpy())
        preds.append(p.cpu().numpy())
        ys.append(y.cpu().numpy())
    return (100 * correct / total, np.concatenate(preds),
            np.concatenate(scores), np.concatenate(ys))


def time_probe(model, loader, opt, scaler, accum, n_steps=12):
    """Time a handful of real optimiser steps to project the epoch cost."""
    model.train()
    lossf = nn.CrossEntropyLoss()
    it = iter(loader)
    # two untimed warm-up steps: the first CUDA kernels are always slow
    for _ in range(2):
        x, y = next(it)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = lossf(model(x.to(DEVICE)), y.to(DEVICE)) / accum
        scaler.scale(loss).backward()
    opt.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    t0, seen = time.time(), 0
    for i in range(n_steps):
        x, y = next(it)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = lossf(model(x.to(DEVICE)), y.to(DEVICE)) / accum
        scaler.scale(loss).backward()
        seen += len(y)
        if (i + 1) % accum == 0:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    opt.zero_grad(set_to_none=True)
    return seen / (time.time() - t0)          # images per second, training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="ViT-B-32-quickgelu")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--blocks", type=int, default=2, help="how many top blocks to unfreeze")
    ap.add_argument("--batch", type=int, default=32, help="micro-batch that fits in VRAM")
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation steps")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5, help="small: the encoder is pretrained")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--max-minutes", type=float, default=60.0)
    ap.add_argument("--force", action="store_true", help="run even if over the budget")
    args = ap.parse_args()

    torch.manual_seed(config.SEED)
    print(f"Fine-tuning {args.arch} ({args.pretrained}), last {args.blocks} block(s)")
    print(f"micro-batch {args.batch} x accum {args.accum} = effective batch "
          f"{args.batch * args.accum}, lr {args.lr} (encoder) / {args.head_lr} (head)\n")

    # ---- data: the same seeded split as every other Phase 3 script ----
    train_ds = load_split("train")
    test_ds = load_split("test")
    y_train = np.array(train_ds.targets)
    tr_idx, va_idx = ic.train_val_indices(y_train)
    print(f"train {len(tr_idx)} | val {len(va_idx)} | test {len(test_ds)}")

    def loader(ds, idx=None, shuffle=False, bs=None):
        d = Subset(ds, idx.tolist()) if idx is not None else ds
        return DataLoader(d, batch_size=bs or args.batch, shuffle=shuffle, num_workers=0)

    tr_loader = loader(train_ds, tr_idx, shuffle=True)
    va_loader = loader(train_ds, va_idx, bs=args.batch * 2)
    te_loader = loader(test_ds, bs=args.batch * 2)

    model = FineTunedCLIP(args.arch, args.pretrained, args.blocks).to(DEVICE)
    enc_params = [p for n, p in model.named_parameters()
                  if p.requires_grad and not n.startswith("head")]
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": args.lr},
         {"params": model.head.parameters(), "lr": args.head_lr}], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    # ---- measure, then decide ----
    ips = time_probe(model, tr_loader, opt, scaler, args.accum)
    epoch_min = len(tr_idx) / ips / 60
    eval_min = (len(va_idx) / (ips * 3)) / 60          # inference is roughly 3x training speed
    total_min = args.epochs * (epoch_min + eval_min) + (len(test_ds) / (ips * 3)) / 60
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"\n  measured {ips:.0f} img/s training, peak VRAM {peak:.2f} GB")
    print(f"  projected: {epoch_min:.1f} min/epoch + {eval_min:.1f} min validation, "
          f"{args.epochs} epochs -> ~{total_min:.0f} min total")
    if total_min > args.max_minutes and not args.force:
        raise SystemExit(
            f"\nSTOPPING: ~{total_min:.0f} min is over the {args.max_minutes:.0f}-minute "
            f"budget.\nRe-run with --force, or lower --epochs / --blocks, or use the "
            f"smaller ViT-B-32 backbone.")

    # ---- train ----
    lossf = nn.CrossEntropyLoss()
    rows, best = [], None
    for epoch in range(args.epochs):
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(tr_loader):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(x.to(DEVICE)), y.to(DEVICE)) / args.accum
            scaler.scale(loss).backward()
            running += loss.item() * args.accum * len(y)
            seen += len(y)
            if (i + 1) % args.accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if seen % (args.batch * 100) == 0:
                done = seen / len(tr_idx)
                el = (time.time() - t0) / 60
                print(f"\r  epoch {epoch}: {seen}/{len(tr_idx)}  loss {running/seen:.4f}  "
                      f"{el:.1f} min elapsed, ~{el/max(done,1e-9)-el:.1f} min left  ",
                      end="", flush=True)
        # flush a partial accumulation group
        if (i + 1) % args.accum:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)

        va_acc, *_ = evaluate(model, va_loader)
        print(f"\r  epoch {epoch}: train loss {running/seen:.4f}  "
              f"validation {va_acc:.2f}%  ({(time.time()-t0)/60:.1f} min)        ")
        rows.append({"epoch": epoch, "train loss": round(running / seen, 4),
                     "val accuracy %": round(va_acc, 2),
                     "minutes": round((time.time() - t0) / 60, 1)})
        if best is None or va_acc > best[0]:
            best = (va_acc, epoch,
                    {k: v.detach().clone().cpu() for k, v in model.state_dict().items()})
            print(f"           ^ best so far, keeping this epoch")

    out_dir = Path(config.RESULTS_DIR) / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "c_finetune_log.csv", index=False)

    # ---- score the test set once, with the epoch validation picked ----
    best_acc, best_epoch, best_state = best
    print(f"\nBest epoch by validation: {best_epoch} ({best_acc:.2f}%). "
          f"Restoring it and scoring the test set once.")
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    te_acc, pred, score, y = evaluate(model, te_loader)
    label = f"CLIP {args.arch.replace('-quickgelu','')} fine-tuned (last {args.blocks})"
    ic.summarise(label, pred, y)
    ic.save_predictions("finetune", pred, score, y)
    torch.save({"state_dict": best_state, "arch": args.arch, "blocks": args.blocks,
                "val_acc": best_acc}, out_dir / "finetuned_clip.pt")
    print("  weights ->", out_dir / "finetuned_clip.pt")


if __name__ == "__main__":
    main()
