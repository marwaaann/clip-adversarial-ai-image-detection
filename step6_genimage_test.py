"""
STEP 6 -- Generalisation test on GenImage (fakes from 7 UNSEEN generators).

Both models were trained only on CIFAKE, whose fakes all come from
Stable Diffusion 1.4. Here we show them fakes from ADM, BigGAN, GLIDE,
Midjourney, SD 1.5, VQDM and Wukong, plus real ImageNet photos.
SD 1.4 itself is absent from Tiny-GenImage, so there is no in-distribution
control column: 7 generators, not 8.

Question for the paper: which model copes better with generators it
has never seen, the CNN or CLIP?  (UnivFD's main claim is that CLIP
features generalise better.)

Output: results/table_d_genimage.csv

Run:  python step6_genimage_test.py   (needs Step 1 and Step 3 done)
"""
from pathlib import Path

import pandas as pd
import torch
from torchvision import datasets, transforms

import config
from models import load_clip_detector, load_cnn, make_loader


def main():
    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    ds = datasets.ImageFolder(config.GENIMAGE_DIR, transform=tf)
    print("Classes:", ds.class_to_idx, "| images:", len(ds))   # expect {'FAKE': 0, 'REAL': 1}

    # group name for each image: the generator for fakes (from the file name), 'Real' for reals
    groups = []
    for path, label in ds.samples:
        name = Path(path).stem
        groups.append("Real" if ds.classes[label] == "REAL" else name.rsplit("_", 1)[0])

    models = {"CNN (minor)": load_cnn(), "CLIP + LogReg": load_clip_detector()}
    preds = {}
    with torch.no_grad():
        for mname, model in models.items():
            out = []
            for x, _ in make_loader(ds):
                out.append(model(x.to(next(model.parameters()).device)).argmax(1).cpu())
            preds[mname] = torch.cat(out)

    labels = torch.tensor(ds.targets)
    rows = []
    for g in sorted(set(groups), key=lambda s: (s != "Real", s)):
        mask = torch.tensor([gg == g for gg in groups])
        row = {"Images": g, "Count": int(mask.sum())}
        for mname, p in preds.items():
            row[f"{mname} acc %"] = (p[mask] == labels[mask]).float().mean().item() * 100
        rows.append(row)
    overall = {"Images": "ALL", "Count": len(ds)}
    for mname, p in preds.items():
        overall[f"{mname} acc %"] = (p == labels).float().mean().item() * 100
    rows.append(overall)

    table = pd.DataFrame(rows).round(2)
    print("\nTABLE D -- accuracy on GenImage (trained on CIFAKE only)\n")
    print(table.to_string(index=False))
    out = Path(config.RESULTS_DIR) / "table_d_genimage.csv"
    table.to_csv(out, index=False)
    print("\nSaved ->", out)


if __name__ == "__main__":
    main()
