"""
PHASE 3f -- Do the Phase 3 accuracy gains survive attack, and do they generalise?

Accuracy on clean CIFAKE is only half the question. Phase 3 produced three
models that beat the Step 3 probe by two to three points; this script asks what
each one is worth under the Table B attacks and on the Table D unseen
generators. A model that is more accurate and equally fragile is a different
proposition from one that is more accurate and tougher.

The three candidates:
  1. CLIP B/32 fine-tuned, last 2 blocks   (97.80% clean)
  2. CLIP B/32 + MLP head                  (97.36% clean)
  3. CNN + CLIP B/32 MLP ensemble, w=0.5   (97.62% clean)

Each is wrapped as a single differentiable module from pixels to two logits, so
the attack goes through the whole pipeline -- for the ensemble that means
gradients flow through the CNN *and* through CLIP at once, which is the honest
way to attack it. An attacker who could only differentiate one branch would be
an artificially weak one.

Everything matches Step 4 so the numbers drop straight into Table B's format:
the same 2,000 images (loaded from Step 4's own file, not re-sampled), the same
FGSM and 10-step PGD at eps = 2, 4, 8 of 255, alpha = eps/4, random start, and
fp32 throughout -- no autocast, so the gradients are exact.

Outputs:
    results/table_h_phase3_attacks.csv     accuracy under each attack
    results/table_i_phase3_genimage.csv    GenImage accuracy and AUROC
    results/table_j_phase3_summary.csv     the clean / PGD / AUROC summary

Run:  python improve_f_attacks.py          (~25-40 min on a 4 GB GPU)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchattacks
from sklearn.metrics import roc_auc_score
from torchvision import datasets, transforms

import config
import improve_common as ic
from improve_a_mlp_head import build_mlp
from improve_c_finetune import FineTunedCLIP
from models import DEVICE, load_clip_detector, load_cnn, load_clip_encoder, make_loader

PHASE3 = Path(config.RESULTS_DIR) / "phase3"


# ============================================================ the candidates
class StandardisedMLPHead(nn.Module):
    """Frozen CLIP encoder -> feature standardisation -> MLP -> 2 logits.

    The StandardScaler from Phase 3a is folded in as a fixed affine layer, so the
    whole thing is one differentiable function of the input pixels.
    """

    def __init__(self, encoder, bundle):
        super().__init__()
        self.encoder = encoder
        cfg = bundle["cfg"]
        self.mlp = build_mlp(len(bundle["feat_mean"]), cfg["hidden"], cfg["dropout"])
        self.mlp.load_state_dict(bundle["state_dict"])
        self.register_buffer("fmean", torch.tensor(bundle["feat_mean"], dtype=torch.float32))
        self.register_buffer("fscale", torch.tensor(bundle["feat_scale"], dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.mlp((self.encoder(x) - self.fmean) / self.fscale)


class Ensemble(nn.Module):
    """0.5 * standardised CNN score + 0.5 * standardised CLIP score, as 2 logits.

    The standardising constants were fixed in Phase 3d from the validation
    scores, so this is a genuine fixed function and an attacker differentiating
    it sees both branches at once.
    """

    def __init__(self, cnn, clip_mlp, k):
        super().__init__()
        self.cnn, self.clip = cnn, clip_mlp
        for name in ("cnn_mu", "cnn_sd", "clip_mu", "clip_sd", "w"):
            self.register_buffer(name, torch.tensor(float(k[name])))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        a = self.cnn(x)
        b = self.clip(x)
        za = ((a[:, 1] - a[:, 0]) - self.cnn_mu) / self.cnn_sd
        zb = ((b[:, 1] - b[:, 0]) - self.clip_mu) / self.clip_sd
        z = (1 - self.w) * za + self.w * zb
        return torch.stack([torch.zeros_like(z), z], dim=1)


def build_candidates():
    """Every model 3f evaluates, each a pixels-to-2-logits module in fp32."""
    models = {}

    # (1) the fine-tuned encoder
    ck = torch.load(PHASE3 / "finetuned_clip.pt", map_location="cpu", weights_only=False)
    ft = FineTunedCLIP(ck["arch"], "openai", ck["blocks"])
    ft.load_state_dict({k: v for k, v in ck["state_dict"].items()})
    models["CLIP B/32 fine-tuned"] = ft.to(DEVICE).eval()

    # (2) frozen encoder + MLP head
    bundle = torch.load(PHASE3 / "mlp_head.pt", map_location="cpu", weights_only=False)
    mlp = StandardisedMLPHead(load_clip_encoder(), bundle).to(DEVICE).eval()
    models["CLIP B/32 + MLP head"] = mlp

    # (3) the ensemble, sharing the exact module from (2)
    k = np.load(PHASE3 / "ensemble_constants.npz")
    models["CNN + CLIP MLP ensemble"] = Ensemble(load_cnn(), mlp, k).to(DEVICE).eval()

    # the two baselines, for the side-by-side
    models["CLIP B/32 + logreg (baseline)"] = load_clip_detector()
    models["CNN (minor project)"] = load_cnn()
    return models


# ============================================================ evaluation
@torch.no_grad()
def acc(model, images, labels, bs=None):
    bs = bs or config.BATCH_SIZE
    correct = 0
    for i in range(0, len(images), bs):
        x = images[i:i + bs].to(DEVICE)
        y = labels[i:i + bs].to(DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
    return 100 * correct / len(images)


def attack_in_batches(atk, images, labels, bs=None):
    """torchattacks works on a batch at a time; 2,000 images will not fit at once."""
    bs = bs or config.BATCH_SIZE
    out = []
    for i in range(0, len(images), bs):
        out.append(atk(images[i:i + bs], labels[i:i + bs]).detach().cpu())
    return torch.cat(out)


def run_attacks(models, images, labels):
    rows = []
    for name, model in models.items():
        t0 = time.time()
        row = {"Model": name, "Clean": round(acc(model, images, labels), 2)}
        print(f"\n=== {name} ===  clean {row['Clean']:.2f}%")
        for eps in config.EPSILONS:
            e = round(eps * 255)
            for kind, atk in (
                ("FGSM", torchattacks.FGSM(model, eps=eps)),
                ("PGD", torchattacks.PGD(model, eps=eps, alpha=eps / 4,
                                         steps=config.PGD_STEPS, random_start=True)),
            ):
                ta = time.time()
                adv = attack_in_batches(atk, images, labels)
                a = acc(model, adv, labels)
                row[f"{kind} {e}/255"] = round(a, 2)
                print(f"  {kind:4s} {e}/255: {a:6.2f}%   ({time.time() - ta:.0f}s)")
        rows.append(row)
        print(f"  model total {(time.time() - t0) / 60:.1f} min")
    return pd.DataFrame(rows)


def run_genimage(models):
    """Accuracy, the real/fake split, and AUROC on the 7,000 unseen-generator images.

    AUROC uses the REAL-minus-FAKE logit difference against the true label, the
    same convention as make_table_d_auroc.py, so these numbers sit beside Table D.
    """
    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    ds = datasets.ImageFolder(config.GENIMAGE_DIR, transform=tf)
    print(f"\nGenImage: {len(ds)} images, classes {ds.class_to_idx}")
    y = np.array(ds.targets)

    rows = []
    for name, model in models.items():
        scores, preds = [], []
        with torch.no_grad():
            for x, _ in make_loader(ds, batch_size=64):
                out = model(x.to(DEVICE)).float()
                scores.append((out[:, 1] - out[:, 0]).cpu().numpy())
                preds.append(out.argmax(1).cpu().numpy())
        s, p = np.concatenate(scores), np.concatenate(preds)
        fake_acc = 100 * float(np.mean(p[y == 0] == 0))
        real_acc = 100 * float(np.mean(p[y == 1] == 1))
        rows.append({
            "Model": name,
            "Overall acc %": round(100 * float(np.mean(p == y)), 2),
            "FAKE acc %": round(fake_acc, 2),
            "REAL acc %": round(real_acc, 2),
            "Predicted FAKE %": round(100 * float(np.mean(p == 0)), 2),
            "AUROC": round(float(roc_auc_score(y, s)), 3),
        })
        print(f"  {name:30s} {rows[-1]['Overall acc %']:6.2f}%  "
              f"FAKE {fake_acc:5.2f}  REAL {real_acc:5.2f}  AUROC {rows[-1]['AUROC']:.3f}")
    return pd.DataFrame(rows)


def main():
    t_start = time.time()
    out = Path(config.RESULTS_DIR)

    # Step 4's own saved images, so this is literally the same 2,000 pictures
    data = torch.load(out / "clip_adv_images.pt")
    images, labels = data["clean"], data["labels"]
    print(f"Attack subset: {len(images)} images (from Step 4's clip_adv_images.pt)")
    print(f"fp32, FGSM and PGD {config.PGD_STEPS} steps, alpha = eps/4, random start")

    models = build_candidates()

    attacks = run_attacks(models, images, labels)
    attacks.to_csv(out / "table_h_phase3_attacks.csv", index=False)
    print("\nSaved ->", out / "table_h_phase3_attacks.csv")

    gen = run_genimage(models)
    gen.to_csv(out / "table_i_phase3_genimage.csv", index=False)
    print("Saved ->", out / "table_i_phase3_genimage.csv")

    # ---- the one summary table ----
    full = {}
    base = ic.baseline_predictions()
    full["CLIP B/32 + logreg (baseline)"] = ic.accuracy_pct(base["probe_pred"], base["y"])
    g = pd.read_csv(out / "table_g_improved_models.csv").set_index("Model")
    for label, key in (("CLIP B/32 fine-tuned", "CLIP fine-tuned (last blocks)"),
                       ("CLIP B/32 + MLP head", "CLIP B/32 + MLP head"),
                       ("CNN + CLIP MLP ensemble", "CNN + CLIP ensemble"),
                       ("CNN (minor project)", "CNN (minor project baseline)")):
        full[label] = float(g.loc[key, "Overall accuracy %"])

    a = attacks.set_index("Model")
    gi = gen.set_index("Model")
    summary = pd.DataFrame([{
        "Model": m,
        "Clean (20,000) %": round(full[m], 2),
        "Clean (2,000 subset) %": a.loc[m, "Clean"],
        "PGD 2/255 %": a.loc[m, "PGD 2/255"],
        "PGD 4/255 %": a.loc[m, "PGD 4/255"],
        "PGD 8/255 %": a.loc[m, "PGD 8/255"],
        "GenImage acc %": gi.loc[m, "Overall acc %"],
        "GenImage AUROC": gi.loc[m, "AUROC"],
    } for m in a.index])
    summary.to_csv(out / "table_j_phase3_summary.csv", index=False)

    print("\n" + "=" * 100)
    print("SUMMARY -- clean accuracy, accuracy under PGD, and unseen-generator AUROC")
    print("=" * 100)
    print(summary.to_string(index=False))
    print("\nSaved ->", out / "table_j_phase3_summary.csv")
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
