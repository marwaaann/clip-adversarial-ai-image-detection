"""
make_figures.py -- the paper's figures, saved as 300-dpi PNGs in results/figures/.

The final system is CLIP ViT-B/32 (QuickGELU, frozen) + MLP head, with the v2-LR
attack detector. Every figure shows that system, except fig3 (see below).

  fig1_accuracy_vs_epsilon.png       FGSM and PGD accuracy, CNN vs the final classifier
  fig2_detector_unseen_attacks.png   v2-LR (3 seeds) vs v1 on six attacks, five unseen
  fig3_generalisation.png            per-generator GenImage accuracy, CNN vs linear probe
  fig4_jpeg_defence.png              JPEG q75 vs an unaware and an adaptive attacker
  fig5_attack_example.png            one image: clean, attacked, amplified difference
  fig6_confusion_matrices.png        CNN and final classifier on the CIFAKE test set
  fig7_accuracy_vs_robustness.png    clean accuracy of every classifier next to PGD
  fig8_false_alarms_processed.png    false alarms on re-saved / resized clean images
  fig9_adaptive_attacks.png          attacks aimed at the detector, with 95% CIs

fig3 is the only one still on the Phase-1 linear probe: per-generator GenImage results
were never measured for the MLP head (Table I has its overall figure only), so there is
no final-model version to draw. Its footnote says so and gives the MLP head's overall.

Numbers are read from results/*.csv, so the figures can never disagree with the tables.
Only fig5 needs a model, to pick an example whose verdict actually flipped.

Every figure also works in black and white: series differ by marker, line style or
hatch as well as by colour. Colours: blue / amber / aqua, checked with the dataviz
validator on every pair (worst colour-blind deltaE 9.0, normal-vision 23.1).

Run:  python make_figures.py      (about 1 minute)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no window needed, just files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from make_table_n_counts import wilson     # same intervals as table_n_wilson_ci.csv

FIG_DIR = Path(config.RESULTS_DIR) / "figures"
RES = Path(config.RESULTS_DIR)

BLUE, AMBER, AQUA = "#2563EB", "#D97706", "#199E70"
INK, MUTED, GRID = "#0F172A", "#64748B", "#E2E8F0"
SEQ = ["#93C5FD", "#3B82F6", "#1E3A8A"]          # one hue, light -> dark: 2, 4, 8/255
EPS = [2, 4, 8]

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "hatch.linewidth": 0.8,
})

MLP = "CLIP B/32 + MLP head"             # the final classifier, as Tables G-J name it


def csv(name):
    return pd.read_csv(RES / name)


def tidy(ax, ygrid=True, xgrid=False):
    """Recessive axes: no top/right spine, a light grid behind the marks."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(ygrid)
    ax.xaxis.grid(xgrid)


def note(fig, text, y=-0.06):
    fig.text(0.01, y, text, fontsize=7.5, color=MUTED, ha="left", va="top", wrap=True)


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  saved {path}  ({path.stat().st_size / 1024:.0f} KB)")
    return path


def mean_std(cell):
    """Table O writes 'mean +- std' as text."""
    m, s = str(cell).split("+-")
    return float(m), float(s)


# ============================================================ 1. accuracy vs epsilon
def fig1_accuracy_vs_epsilon():
    h = csv("table_h_phase3_attacks.csv").set_index("Model")
    strong = csv("table_b_cnn_strong_pgd.csv")
    cnn = "CNN (minor project)"
    xs = [0] + EPS

    def row(model, attack):
        return [h.loc[model, "Clean"]] + [h.loc[model, f"{attack} {e}/255"] for e in EPS]

    # the CNN's PGD line uses the STRONGER attack (50 steps, 5 restarts) from the check
    cnn_pgd = [h.loc[cnn, "Clean"]] + list(strong["PGD 50 steps, 5 restarts %"])
    series = [
        ("CNN, FGSM", row(cnn, "FGSM"), BLUE, "-", "o"),
        ("CNN, PGD (50 steps, 5 restarts)", cnn_pgd, BLUE, "--", "s"),
        ("CLIP + MLP head, FGSM", row(MLP, "FGSM"), AMBER, "-", "^"),
        ("CLIP + MLP head, PGD", row(MLP, "PGD"), AMBER, "--", "D"),
    ]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhline(50, color=MUTED, lw=1, ls=":", zorder=1)
    for label, ys, colour, ls, marker in series:
        ax.plot(xs, ys, color=colour, ls=ls, marker=marker, lw=2, markersize=6,
                markeredgecolor="white", markeredgewidth=1.2, label=label, zorder=3)

    ax.set_xticks(xs)
    ax.set_xticklabels(["0\n(clean)", "2/255", "4/255", "8/255"])
    ax.set_xlabel("Perturbation budget  (epsilon)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlim(-0.4, 11.6)
    ax.set_ylim(-4, 100)
    ax.set_title("Both classifiers collapse under attack; CLIP collapses first")
    ax.legend(loc="upper right", fontsize=8.5)
    tidy(ax)

    mlp_pgd = [h.loc[MLP, f"PGD {e}/255"] for e in EPS]
    ax.text(8.3, 0, ("0.00% at every epsilon" if max(mlp_pgd) == 0
                     else f"{max(mlp_pgd):.2f}% or below"),
            color=AMBER, fontsize=8.5, va="center", ha="left")
    ax.text(11.5, 51.5, "chance", color=MUTED, fontsize=8, va="bottom", ha="right")
    note(fig, "2,000 CIFAKE test images (Table H). The CNN's PGD line uses the stronger "
              "attack: 50 steps, 5 random restarts.", y=-0.07)
    return save(fig, "fig1_accuracy_vs_epsilon.png")


# ============================================================ 2. detection, unseen attacks
def fig2_detector_unseen_attacks():
    o = csv("table_o_seeds.csv")
    m = csv("table_m_detector_v2.csv")
    attacks = list(dict.fromkeys(o["Attack"]))
    seen = dict(zip(o["Attack"], o["Seen in training?"]))

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.9), sharey=True)
    xs = np.arange(len(attacks))
    off = 0.22
    lows = []
    for ax, e in zip(axes, EPS):
        oe = o[o["eps"] == f"{e}/255"].set_index("Attack").loc[attacks]
        me = m[m["eps"] == f"{e}/255"].set_index("Attack").loc[attacks]
        v1 = me["v1 det@matchedFPR %"].to_numpy()
        at05 = np.array([mean_std(c) for c in oe["det@0.5 %"]])
        atm = np.array([mean_std(c) for c in oe["det@matched %"]])
        lows += [v1.min(), at05[:, 0].min()]

        ax.plot(xs - off, v1, ls="none", marker="^", ms=7, color=AMBER, mec="white",
                mew=1, label="v1, matched threshold (1 seed)", zorder=3)
        ax.errorbar(xs, at05[:, 0], yerr=at05[:, 1], ls="none", marker="o", ms=6.5,
                    mfc="white", mec=BLUE, mew=1.6, ecolor=BLUE, elinewidth=1.2,
                    capsize=2.5, label="v2-LR, 0.5 threshold (3 seeds)", zorder=3)
        ax.errorbar(xs + off, atm[:, 0], yerr=atm[:, 1], ls="none", marker="s", ms=6.5,
                    color=BLUE, mec="white", mew=1, ecolor=BLUE, elinewidth=1.2,
                    capsize=2.5, label="v2-LR, matched threshold (3 seeds)", zorder=4)
        ax.set_title(f"{e}/255", fontsize=10)
        ax.set_xticks(xs)
        ax.set_xticklabels([a + ("\n(seen)" if seen[a] == "yes" else "") for a in attacks],
                           rotation=40, ha="right", fontsize=8)
        tidy(ax)
    axes[0].set_ylabel("Successful attacks caught (%)")
    v1_worst = 100 - m["v1 det@matchedFPR %"].min()
    axes[0].set_ylim(np.floor(min(lows) / 5) * 5 - 2, 102)
    axes[0].legend(loc="lower left", fontsize=7.5, handletextpad=0.3)

    worst = min(mean_std(c)[0] for c in o.loc[o["Seen in training?"] != "yes",
                                              "det@matched %"])
    fig.suptitle(f"v2-LR catches all six attacks; v1 missed up to {v1_worst:.0f}%",
                 fontsize=11, fontweight="bold", y=1.02)
    note(fig, f"Only images the attack actually fooled are counted. v2-LR, matched "
              f"threshold: at least {worst:.2f}% on every unseen attack (mean over seeds "
              f"42/43/44, error bars one std; Table O). v1 is the 4-feature detector of "
              f"Table L, seed 42 (Table M). Both thresholds give 1.59% false alarms on "
              f"pristine clean images, except v2-LR at 0.5, which gives "
              f"{csv('table_m_fpr.csv').set_index('Detector').loc['v2-LR', 'FPR on 19,000 held-out %']:.2f}%.",
         y=-0.12)
    return save(fig, "fig2_detector_unseen_attacks.png")


# ============================================================ 3. generalisation
def fig3_generalisation():
    d_all = csv("table_d_genimage.csv")
    d = d_all[d_all["Images"] != "ALL"]
    all_row = d_all.query("Images == 'ALL'").iloc[0]
    mlp_all = csv("table_i_phase3_genimage.csv").set_index("Model").loc[MLP, "Overall acc %"]

    labels = d["Images"].tolist()
    xs = np.arange(len(labels))
    w = 0.38

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhline(50, color=MUTED, lw=1, ls=":", zorder=1)
    ax.text(-0.45, 51.5, "chance", color=MUTED, fontsize=8, ha="left")
    ax.bar(xs - w / 2, d["CNN (minor) acc %"], w * 0.94, color=BLUE,
           label="CNN (minor project)", zorder=3)
    ax.bar(xs + w / 2, d["CLIP + LogReg acc %"], w * 0.94, color=AMBER, hatch="///",
           edgecolor="white", linewidth=0, label="CLIP + logistic regression", zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Only Stable-Diffusion-derived generators are detected")
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    tidy(ax)
    note(fig, f"All 7,000 images: CNN {all_row['CNN (minor) acc %']:.2f}%, CLIP linear "
              f"probe {all_row['CLIP + LogReg acc %']:.2f}%. The final MLP head was "
              f"measured overall only: {mlp_all:.2f}% (Table I). 'Real' is the 3,500 "
              f"genuine photographs; SD14 is absent from the dataset.", y=-0.04)
    return save(fig, "fig3_generalisation.png")


# ============================================================ 4. JPEG defence
def fig4_jpeg_defence():
    e2 = csv("table_e2_jpeg_defense_mlp.csv").set_index("Images")
    f2 = csv("table_f2_adaptive_attack_mlp.csv")
    no_def = [e2.loc[f"PGD {e}/255", "No defence %"] for e in EPS]
    oblivious = f2["MLP+JPEG, oblivious PGD %"].to_numpy()
    adaptive = f2["MLP+JPEG, adaptive BPDA PGD %"].to_numpy()
    caught = f2["v2-LR on adaptive PGD @matched %"].to_numpy()

    xs = np.arange(len(EPS))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    bars = [(no_def, BLUE, "", "No defence"),
            (oblivious, AMBER, "///", "JPEG q75, attacker unaware"),
            (adaptive, AQUA, "...", "JPEG q75, adaptive attacker (BPDA)")]
    for i, (vals, colour, hatch, label) in enumerate(bars):
        pos = xs + (i - 1) * w
        ax.bar(pos, vals, w * 0.92, color=colour, hatch=hatch, edgecolor="white",
               linewidth=0, label=label, zorder=3)
        for xp, v in zip(pos, vals):
            ax.text(xp, v + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{e}/255" for e in EPS])
    ax.set_xlabel("PGD perturbation budget  (epsilon)")
    ax.set_ylabel("Classifier accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("JPEG rescues the classifier, until the attacker knows about it", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=3, fontsize=8,
              columnspacing=1.4, handlelength=1.6)
    tidy(ax)
    note(fig, "CLIP B/32 + MLP head, the 1,000 held-out images (Table F2; no-defence "
              "bars from Table E2, which is 0.00% on all 2,000, so also on these). The "
              "adaptive attack aims at the JPEG step, not the detector: v2-LR still "
              "flags " + " / ".join(f"{c:.1f}" for c in caught) + "% of its images "
              "(matched threshold).", y=-0.04)
    return save(fig, "fig4_jpeg_defence.png")


# ============================================================ 5. attack example
def fig5_attack_example():
    """Needs the model only to pick an image whose verdict actually flipped."""
    import torch

    import phase4_common as p4
    from models import DEVICE

    data = torch.load(p4.ADV_FILE)              # attacked against the MLP head
    clean, adv, labels = data["clean"], data["PGD_8"], data["labels"]
    model = p4.load_mlp_classifier()
    with torch.no_grad():
        p_clean = model(clean[:400].to(DEVICE)).argmax(1).cpu()
        p_adv = model(adv[:400].to(DEVICE)).argmax(1).cpu()
    flipped = ((p_clean == labels[:400]) & (p_adv != labels[:400])).nonzero().flatten()
    i = int(flipped[0]) if len(flipped) else 0
    names = ["FAKE", "REAL"]
    print(f"  example image {i}: {names[int(p_clean[i])]} -> {names[int(p_adv[i])]}")

    c = clean[i].permute(1, 2, 0).numpy()
    a = adv[i].permute(1, 2, 0).numpy()
    diff = a - c
    factor = 0.5 / np.abs(diff).max()
    amp = np.clip(0.5 + diff * factor, 0, 1)          # centred on mid grey

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    panels = [(c, "Clean", f"classifier says {names[int(p_clean[i])]}"),
              (a, "PGD 8/255", f"classifier says {names[int(p_adv[i])]}"),
              (amp, "Difference", f"amplified {factor:.0f}x")]
    for ax, (img, title, sub) in zip(axes, panels):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(sub, fontsize=8, color=MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
    fig.suptitle("A change of at most 8 grey levels flips the verdict",
                 fontsize=11, fontweight="bold", y=1.04)
    fig.text(0.5, -0.06, "CLIP B/32 + MLP head. In the difference panel, mid grey means "
             "no change; lighter and darker pixels are the added perturbation.",
             fontsize=7.5, color=MUTED, ha="center")
    return save(fig, "fig5_attack_example.png")


# ============================================================ 6. confusion matrices
def fig6_confusion_matrices():
    g = csv("table_g_improved_models.csv").set_index("Model")
    models = [("CNN (minor project baseline)", "CNN (minor project)"),
              (MLP, "CLIP B/32 + MLP head (final)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    fig.subplots_adjust(wspace=0.35)
    for ax, (key, title) in zip(axes, models):
        row = g.loc[key]
        n_per_class = int(row["Test images"]) // 2       # CIFAKE's test split is balanced
        f2r, r2f = int(row["FAKE called REAL"]), int(row["REAL called FAKE"])
        cm = np.array([[n_per_class - f2r, f2r], [r2f, n_per_class - r2f]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=n_per_class)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cm[r, c]:,}\n{cm[r, c] / n_per_class * 100:.2f}%",
                        ha="center", va="center", fontsize=9.5,
                        color="white" if cm[r, c] > n_per_class * 0.6 else INK)
        ax.set_xticks([0, 1], ["FAKE", "REAL"])
        ax.set_yticks([0, 1], ["FAKE", "REAL"])
        ax.set_xlabel("Predicted")
        if ax is axes[0]:
            ax.set_ylabel("Actual")
        ax.set_title(f"{title}\n{row['Overall accuracy %']:.2f}% overall", fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)

    cnn, mlp = g.loc[models[0][0]], g.loc[MLP]
    fig.suptitle("Where each model makes its mistakes  (20,000 CIFAKE test images)",
                 fontsize=11, fontweight="bold", y=1.06)
    note(fig, f"The CNN misses {int(cnn['FAKE called REAL'])} fakes but wrongly accuses "
              f"{int(cnn['REAL called FAKE'])} real photos; the MLP head's errors are nearly "
              f"balanced ({int(mlp['FAKE called REAL'])} / {int(mlp['REAL called FAKE'])}). "
              f"Table G.")
    return save(fig, "fig6_confusion_matrices.png")


# ============================================================ 7. accuracy vs robustness
def fig7_accuracy_vs_robustness():
    g = csv("table_g_improved_models.csv")
    j = csv("table_j_phase3_summary.csv").set_index("Model")
    # Table G and Table J name the same models differently
    in_j = {"CLIP B/32 + logreg (Step 3 baseline)": "CLIP B/32 + logreg (baseline)",
            "CNN (minor project baseline)": "CNN (minor project)",
            MLP: MLP,
            "CLIP fine-tuned (last blocks)": "CLIP B/32 fine-tuned",
            "CNN + CLIP ensemble": "CNN + CLIP MLP ensemble"}
    g = g.sort_values("Overall accuracy %").reset_index(drop=True)
    ys = np.arange(len(g))

    fig, (ax_c, ax_p) = plt.subplots(1, 2, figsize=(8.8, 3.9), sharey=True,
                                     gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.08})
    for y, (_, r) in zip(ys, g.iterrows()):
        final = r["Model"] == MLP
        ax_c.errorbar(r["Overall accuracy %"], y,
                      xerr=[[r["Overall accuracy %"] - r["CI low %"]],
                            [r["CI high %"] - r["Overall accuracy %"]]],
                      marker="o", ms=6.5, color=AMBER if final else INK, mec="white",
                      ecolor=MUTED, elinewidth=1.2, capsize=2.5, zorder=3)
        ax_c.text(r["CI high %"] + 0.12, y, f"{r['Overall accuracy %']:.2f}",
                  va="center", fontsize=7.5)
    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([m + ("  (final)" if m == MLP else "") for m in g["Model"]],
                         fontsize=8)
    ax_c.set_xlabel("Clean accuracy, 20,000 images (%)")
    ax_c.set_xlim(94, 99)
    ax_c.set_title("Clean accuracy, with 95% CI", fontsize=10)
    tidy(ax_c, ygrid=False, xgrid=True)

    markers = ["o", "s", "D"]
    for y, m in zip(ys, g["Model"]):
        if m not in in_j:
            ax_p.text(1, y, "not attacked", va="center", fontsize=7.5, color=MUTED)
            continue
        for k, (e, colour, mk) in enumerate(zip(EPS, SEQ, markers)):
            v = j.loc[in_j[m], f"PGD {e}/255 %"]
            ax_p.plot(v, y + (k - 1) * 0.22, ls="none", marker=mk, ms=6, color=colour,
                      mec=INK, mew=0.6, zorder=3)
    for k, (e, colour, mk) in enumerate(zip(EPS, SEQ, markers)):     # one legend entry each
        ax_p.plot([], [], ls="none", marker=mk, ms=6, color=colour, mec=INK, mew=0.6,
                  label=f"PGD {e}/255")
    ax_p.set_xlim(-2, 60)
    ax_p.set_xlabel("Accuracy under PGD, 2,000 images (%)")
    ax_p.set_title("Accuracy under attack", fontsize=10)
    ax_p.legend(loc="upper right", fontsize=7.5)
    tidy(ax_p, ygrid=False, xgrid=True)
    ax_p.tick_params(axis="y", length=0)

    fig.suptitle("Higher clean accuracy bought no robustness",
                 fontsize=11, fontweight="bold", y=1.02)
    best = j.drop(index="CNN (minor project)")["PGD 2/255 %"].max()
    note(fig, f"Every CLIP-based classifier falls to {best:.2f}% or below at PGD 2/255, "
              f"whatever its clean accuracy; only the CNN keeps some accuracy at the "
              f"smallest budget. Tables G (clean, 95% bootstrap CI) and J (PGD, 10 steps).",
         y=-0.06)
    return save(fig, "fig7_accuracy_vs_robustness.png")


# ============================================================ 8. false alarms, processed images
def fig8_false_alarms_processed():
    t = csv("table_m4_false_alarms.csv")
    short = {
        "CIFAKE pristine PNG (reference)": "Pristine PNG (reference)",
        "CIFAKE JPEG q90": "JPEG q90",
        "CIFAKE JPEG q75": "JPEG q75",
        "CIFAKE JPEG q50": "JPEG q50",
        "CIFAKE downscale-upscale 32-24-32": "Resized 32-24-32",
        "HELD OUT: JPEG q40 (below training range)": "JPEG q40 *",
        "HELD OUT: down-up mid=24 bilinear": "Resized, bilinear *",
        "HELD OUT: down-up mid=24 lanczos": "Resized, lanczos *",
        "HELD OUT: bigshrink 256 then lanczos": "256 px shrunk to 32 *",
        "GenImage TEST all (held out)": "GenImage (JPEG photos) †",
        "NEVER-SEEN SOURCE: ethz/food101 shrunk to 32x32": "Food-101 shrunk †",
    }
    t = t[t["Clean images"].isin(short)].set_index("Clean images").loc[list(short)]
    series = [("v2-LR @0.5 %", "v2-LR, 0.5 threshold", AMBER, "///"),
              ("v2-LR @matched %", "v2-LR, matched threshold (default)", BLUE, ""),
              ("v3 @matched %", "v3, matched threshold", AQUA, "...")]
    ys = np.arange(len(t))[::-1].astype(float)
    ys[:-2] += 0.6                                   # a gap before the out-of-scope rows
    h = 0.26

    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    for k, (col, label, colour, hatch) in enumerate(series):
        pos = ys + (1 - k) * h
        vals = t[col].to_numpy()
        ax.barh(pos, vals, h * 0.9, color=colour, hatch=hatch, edgecolor="white",
                linewidth=0, label=label, zorder=3)
        for yp, v in zip(pos, vals):
            ax.text(v + 1, yp, f"{v:.1f}" if v >= 0.05 else "0", va="center", fontsize=6.5)
    ax.set_yticks(ys)
    ax.set_yticklabels(list(short.values()), fontsize=8)
    ax.axhline((ys[-3] + ys[-2]) / 2, color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Clean images flagged as attacked (%)")
    ax.set_title("The matched threshold trades false alarms on processed images\n"
                 "for resistance to adaptive attacks", fontsize=10.5)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.2), fontsize=7.5)
    tidy(ax, ygrid=False, xgrid=True)

    n2 = csv("table_n2_orthogonal.csv").iloc[0]
    rs = t.loc["CIFAKE downscale-upscale 32-24-32"]
    note(fig, f"Every image here is clean. Resized 32-24-32: flagged {rs['v2-LR @matched %']:.1f}% "
              f"at the matched threshold vs {rs['v2-LR @0.5 %']:.1f}% at 0.5; in exchange, "
              f"the 100-step orthogonal attack gets past both classifier and detector "
              f"{n2['v2-LR fools BOTH @matched %']:.2f}% of the time instead of "
              f"{n2['v2-LR fools BOTH @0.5 %']:.2f}% (Table N2). * processing never seen in "
              f"detector training. † not native 32x32 CIFAKE-style images: outside the "
              f"detector's scope. Tables M2-M4.", y=-0.02)
    return save(fig, "fig8_false_alarms_processed.png")


# ============================================================ 9. adaptive attacks
def fig9_adaptive_attacks():
    counts = csv("table_n_counts.csv").set_index("CSV")["Classifier correct before attack"]
    rows = []                                          # (label, csv, row)
    q75 = csv("table_n_q75.csv").query("eps == '8/255'")
    for _, r in q75.iterrows():
        name = ("PGD, no evasion" if r["Attack"].startswith("PGD (") else "PGD then JPEG q75")
        rows.append((name + "  (10 steps)", "table_n_q75.csv", r))
    for _, r in csv("table_n_bpda.csv").query("eps == '8/255'").iterrows():
        w = r["Attack"].split("weight ")[1].rstrip(")")
        rows.append((f"BPDA PGD, weight {w}  (10 steps)", "table_n_bpda.csv", r))
    for _, r in csv("table_n2_orthogonal.csv").iterrows():
        rows.append(("Orthogonal PGD  (100 steps, 2 restarts)", "table_n2_orthogonal.csv", r))

    ys = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    styles = [("0.5", "0.5 threshold", "o", "white", 0.13),
              ("matched", "matched threshold (default)", "s", BLUE, -0.13)]
    top = 0
    for y, (label, src, r) in zip(ys, rows):
        n = int(counts[src])
        for tn, _, mk, face, dy in styles:
            p = r[f"v2-LR fools BOTH @{tn} %"]
            k = int(round(p / 100 * n))
            lo, hi = wilson(k, n)
            top = max(top, hi)
            ax.errorbar(p, y + dy, xerr=[[p - lo], [hi - p]], ls="none", marker=mk, ms=6.5,
                        mfc=face, mec=BLUE, mew=1.6, ecolor=BLUE, elinewidth=1.2,
                        capsize=2.5, zorder=3)
            ax.text(hi + 0.8, y + dy, f"{k}/{n}", va="center", fontsize=7, color=MUTED)
    for tn, lab, mk, face, _ in styles:
        ax.errorbar([], [], ls="none", marker=mk, ms=6.5, mfc=face, mec=BLUE, mew=1.6,
                    label=f"v2-LR, {lab}")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlim(-1, top + 8)
    ax.set_xlabel("Fools BOTH classifier and detector (% of images, 95% CI)")
    ax.set_title("Gradient attacks aimed at v2-LR fail at 10 steps and succeed at 100",
                 fontsize=10.5)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.25), fontsize=7.5)
    tidy(ax, ygrid=False, xgrid=True)
    jq = q75[q75["Attack"] == "PGD then JPEG q75"].iloc[0]
    note(fig, "All at eps 8/255, final system. 'Fools both' = the classifier was right "
              "before the attack, wrong after it, and the detector did not flag the image; "
              "the count beside each point is out of the images the classifier got right "
              "(Wilson 95% intervals). PGD then JPEG q75 uses no detector gradients: the "
              "re-save undoes most of the attack (classifier back to "
              f"{jq['Classifier accuracy %']:.1f}%), and the few it leaves wrong slip "
              "past. The orthogonal attack ran on 80 images, so its interval is wide. "
              "Tables N, N2 and table_n_counts.csv.", y=-0.02)
    return save(fig, "fig9_adaptive_attacks.png")


FIGURES = [fig1_accuracy_vs_epsilon, fig2_detector_unseen_attacks, fig3_generalisation,
           fig4_jpeg_defence, fig5_attack_example, fig6_confusion_matrices,
           fig7_accuracy_vs_robustness, fig8_false_alarms_processed, fig9_adaptive_attacks]

# figures an earlier version of this script made, superseded by the final-model ones
RETIRED = ["fig2_detector_roc.png"]


if __name__ == "__main__":
    print("Writing figures to", FIG_DIR.resolve(), "\n")
    for old in RETIRED:
        if (FIG_DIR / old).exists():
            (FIG_DIR / old).unlink()
            print(f"  removed {old} (superseded)")
    saved = [f() for f in FIGURES]
    print(f"\nDone. {len(saved)} figures.")
