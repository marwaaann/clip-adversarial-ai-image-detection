"""
app.py -- a small Streamlit demo of the whole project, in one page.

Pick a demo image (or upload one) and it shows you:
  1. the image shrunk to 32x32, which is all the models ever see
  2. the final classifier's verdict: frozen CLIP ViT-B/32 (QuickGELU) + MLP head (Phase 3)
  3. the old CNN's verdict (the minor project, for comparison)
  4. the attack detector's verdict -- is this image adversarially manipulated?
     Detector v2-LR (Phase 4c) at the matched threshold by default; v3 and the 0.5
     threshold can be selected.
  5. optionally, a JPEG q75 re-save before any of that
  6. an attack demo: FGSM, PGD, BIM, MI-FGSM, APGD-CE or Square at 2, 4 or 8/255

This is a prototype for showing people what the project does. It is not a product.

Only layout lives here. Every model, attack, detector and JPEG call is imported from
the project's own scripts, and every number on the page is read from a results CSV,
so the demo cannot drift from the experiments.

Run:  streamlit run app.py
"""
import os
from pathlib import Path

# Every path in config.py ("results", "weights/cnn_model.pth", ...) is relative to the
# repository root. Move there first, so the app works no matter which folder it was
# started from (on Streamlit Community Cloud, or locally). This must happen before the
# project modules are imported, because phase4_common creates results/phase4 on import.
APP_DIR = Path(__file__).resolve().parent
os.chdir(APP_DIR)

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

import config
import phase4_common as p4
from models import DEVICE, load_cnn
# reuse the project's own helpers so the demo matches the experiments exactly
from phase4_b_more_attacks import ATTACKS as ATTACKS_4B
from phase4_features_v2 import extract_features_v2
from step1_download_datasets import to_32x32
from step5_attack_detector import jpeg_resave

CLASS_NAMES = ["FAKE", "REAL"]      # index 0 = FAKE, index 1 = REAL (as in models.py)
JPEG_QUALITY = 75
RES = APP_DIR / config.RESULTS_DIR

# Every attack the experiments ran, built by the experiments' own code. Each one takes
# under a second on a single image on the project laptop (measured), so all six are offered.
ATTACK_BUILDERS = {
    "FGSM": lambda m, e: p4.build_attack(m, "FGSM", e),
    "PGD": lambda m, e: p4.build_attack(m, "PGD", e),
    **{name: build for name, build, _ in ATTACKS_4B},
}
ATTACK_NOTES = {
    "FGSM": "One step along the sign of the gradient. The detector was trained on FGSM.",
    "PGD": "10 smaller steps from a random start, each pulled back inside the budget. "
           "Never seen by the detector in training.",
    "BIM": "Like PGD but always starting from the clean image. Unseen in training.",
    "MI-FGSM": "10 steps with momentum, which carries the attack past small bumps. "
               "Unseen in training.",
    "APGD-CE": "Adapts its own step size as it goes. Unseen in training.",
    "Square": "Black-box: never looks at a gradient, only at the classifier's answers, "
              "with a budget of 500 queries. Unseen in training.",
}
EPS_CHOICES = [2, 4, 8]                 # out of 255, as in every table

DETECTORS = {"v2-LR (main)": "v2-LR", "v3 (resize-robust)": "v3"}
THRESHOLDS = ["Matched (1.59% false alarms)", "0.5"]


# ============================================================ numbers from the CSVs
def csv_value(file, key_col, key, col):
    """One number from a results table, or None if the table is not there yet."""
    try:
        df = pd.read_csv(RES / file)
        return float(df.loc[df[key_col] == key, col].iloc[0])
    except Exception:
        return None


def pct(v, dp=2):
    return "--" if v is None else f"{v:.{dp}f}%"


def headline_numbers():
    """Everything the page quotes, read once from the tables that measured it."""
    return {
        "clf_acc": csv_value("table_g_improved_models.csv", "Model",
                             "CLIP B/32 + MLP head", "Overall accuracy %"),
        "cnn_acc": csv_value("table_g_improved_models.csv", "Model",
                             "CNN (minor project baseline)", "Overall accuracy %"),
        "clf_pgd8": csv_value("table_h_phase3_attacks.csv", "Model",
                              "CLIP B/32 + MLP head", "PGD 8/255"),
        "clf_genimage": csv_value("table_j_phase3_summary.csv", "Model",
                                  "CLIP B/32 + MLP head", "GenImage acc %"),
        "fpr_05": csv_value("table_m_fpr.csv", "Detector", "v2-LR",
                            "FPR on 19,000 held-out %"),
        "fpr_matched": 100 * p4.TARGET_FPR,
        "gen_05": csv_value("table_m2_deployment_check.csv", "Clean images",
                            "GenImage all (original JPEG)", "v2-LR @0.5 FPR %"),
        "gen_matched": csv_value("table_m2_deployment_check.csv", "Clean images",
                                 "GenImage all (original JPEG)", "v2-LR @matched FPR %"),
        "downup_matched": csv_value("table_m2_deployment_check.csv", "Clean images",
                                    "CIFAKE downscale-upscale 32-24-32",
                                    "v2-LR @matched FPR %"),
        "downup_05": csv_value("table_m2_deployment_check.csv", "Clean images",
                               "CIFAKE downscale-upscale 32-24-32", "v2-LR @0.5 FPR %"),
        "n2_05": csv_value("table_n2_orthogonal.csv", "Aimed at", "v2-LR",
                           "v2-LR fools BOTH @0.5 %"),
        "n2_matched": csv_value("table_n2_orthogonal.csv", "Aimed at", "v2-LR",
                                "v2-LR fools BOTH @matched %"),
    }


# ---- design tokens, mirrored in the CSS below ----
TEXT, MUTED = "#0F172A", "#64748B"
PRIMARY, PRIMARY_TINT = "#1D4ED8", "#DBEAFE"
SUCCESS, SUCCESS_TINT = "#15803D", "#DCFCE7"
DANGER, DANGER_TINT = "#DC2626", "#FEE2E2"
WARNING, WARNING_TINT = "#D97706", "#FEF3C7"
SURFACE, BORDER = "#EEF2FA", "#E2E8F0"
PAGE_BG = "#F4F6FB"

TITLE = "Adversarial Attack Detection Using CLIP-Based Model"

st.set_page_config(page_title=TITLE,
                   page_icon=":material/verified_user:", layout="wide")


# ============================================================ icons
# Lucide icon paths (lucide.dev, ISC licence), inlined so nothing is fetched online.
# Only the inner shapes are stored; icon_svg() wraps them in an <svg>.
ICONS = {
    "shield_check": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6'
                    'a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 '
                    '19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "shield_alert": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6'
                    'a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 '
                    '19 5a1 1 0 0 1 1 1z"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    "bot": '<path d="M12 8V4H8"/><rect width="16" height="12" x="4" y="8" rx="2"/>'
           '<path d="M2 14h2"/><path d="M20 14h2"/><path d="M15 13v2"/><path d="M9 13v2"/>',
    "arrow_left_right": '<path d="M8 3 4 7l4 4"/><path d="M4 7h16"/><path d="m16 21 4-4-4-4"/>'
                        '<path d="M20 17H4"/>',
    "wrench": '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1'
              '-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 '
              '3.76z"/>',
    "circle_check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "circle_x": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
            '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
            '<path d="M7 12h10"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/>'
              '<circle cx="12" cy="12" r="2"/>',
    "activity": '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 '
                '2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/>',
    "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" '
           'y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/>'
           '<path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/>'
           '<path d="M9 20v2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/>'
            '<path d="M12 8h.01"/>',
    "trending_down": '<path d="M16 17h6v-6"/><path d="m22 17-8.5-8.5-5 5L2 7"/>',
}


def icon_svg(name, color, size=20):
    """One Lucide icon as inline SVG: stroke-width 2, rounded caps."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
            f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


# ============================================================ styling
# IMPORTANT: the font-family rule must never reach Streamlit's Material icon spans.
# Those spans carry their own font-family ("Material Symbols Rounded"); a broad
# selector such as [class*="st-"] overrides it and the icon degrades into its
# ligature text ("info", "upload"). So we set the font on the document root only,
# let it inherit, and then re-assert the icon font defensively.
CSS = f"""
<style>
:root {{
  --bg:#FFFFFF; --surface:{SURFACE}; --border:{BORDER};
  --text:{TEXT}; --muted:{MUTED};
  --primary:{PRIMARY}; --success:{SUCCESS}; --danger:{DANGER}; --warning:{WARNING};
  --radius:12px; --shadow:0 1px 2px rgba(15,23,42,.06);
}}

/* ---------- fonts: root only, so inheritance does the work ---------- */
html, body, .stApp {{
  font-family: Inter, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  color: var(--text);
}}

/* ---------- never restyle an icon ---------- */
[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-symbols-outlined,
span[class*="material-symbols"],
[data-testid="stExpanderIcon"],
[data-testid="stIconMaterial"] * {{
  font-family: "Material Symbols Rounded", "Material Symbols Outlined" !important;
  font-weight: normal !important;
  font-style: normal !important;
  letter-spacing: normal !important;
  text-transform: none !important;
  font-feature-settings: "liga" !important;
  -webkit-font-feature-settings: "liga" !important;
  font-variant-ligatures: common-ligatures !important;
}}

/* ---------- hide Streamlit chrome ---------- */
#MainMenu, footer,
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ height: 0 !important; min-height: 0 !important; }}

/* ---------- centred, max 1100px, 8px spacing grid ---------- */
.block-container, [data-testid="stMainBlockContainer"] {{
  max-width: 1100px;
  padding-top: 32px !important;
  padding-bottom: 48px !important;
}}

/* ---------- page background (cards sit on a soft blue-grey) ---------- */
.stApp {{ background:{PAGE_BG} !important; }}

/* ---------- top bar ---------- */
.topbar {{
  display:flex; align-items:center; gap:16px;
  background:#fff; border:1px solid var(--border); border-radius:16px;
  padding:18px 22px; box-shadow:0 2px 10px rgba(15,23,42,.05);
}}
.logo {{
  width:48px; height:48px; border-radius:14px; flex:0 0 48px;
  display:inline-flex; align-items:center; justify-content:center;
  background:var(--primary);
}}

/* ---------- typography ---------- */
.h1 {{ font-size:26px; font-weight:700; letter-spacing:-.02em; margin:0 0 4px; line-height:1.25; }}
.sub {{ font-size:14.5px; color:var(--muted); margin:0; line-height:1.55; }}
.note {{ font-size:13px; color:var(--muted); margin:8px 0 0; }}
.sect {{
  display:flex; align-items:center; gap:8px;
  font-size:19px; font-weight:700; letter-spacing:-.01em; margin:4px 0 14px;
}}
.sect::before {{
  content:""; width:4px; height:20px; border-radius:4px; background:var(--primary);
}}
.cap {{ font-size:13px; color:var(--muted); margin:8px 0 0; line-height:1.55; }}

/* small upper-case label, as in the mock-up */
.tag {{
  display:inline-block; padding:3px 8px; border-radius:6px;
  background:{PRIMARY_TINT}; color:var(--primary);
  font-size:11px; font-weight:700; letter-spacing:.06em; text-transform:uppercase;
}}
.tag.grey {{ background:#E2E8F0; color:#334155; }}

/* ---------- cards ---------- */
.card {{
  background:#fff; border:1px solid var(--border); border-radius:16px;
  padding:20px 22px; box-shadow:0 2px 10px rgba(15,23,42,.05);
}}
.card + .card {{ margin-top:14px; }}
.card-top {{ display:flex; align-items:center; justify-content:space-between; gap:8px; }}
.card-title {{ font-size:19px; font-weight:700; letter-spacing:-.01em; margin:12px 0 2px; }}
.barlabel {{
  display:flex; justify-content:space-between; align-items:baseline;
  font-size:13.5px; color:#334155; margin-top:14px;
}}
.barlabel b {{ font-size:20px; color:var(--text); font-variant-numeric:tabular-nums; }}
.barwrap {{ position:relative; margin-top:8px; }}
.marker {{
  position:absolute; top:-4px; width:3px; height:18px; border-radius:2px;
  background:var(--text); transform:translateX(-50%);
}}
.barfoot {{
  display:flex; justify-content:space-between; font-size:12px; color:var(--muted);
  margin-top:6px;
}}

/* Streamlit bordered containers become white cards */
div[class*="st-key-card_"] {{
  background:#fff !important; border:1px solid var(--border) !important;
  border-radius:16px !important; box-shadow:0 2px 10px rgba(15,23,42,.05);
  padding:18px 20px !important;
}}
.footer {{
  text-align:center; font-size:12.5px; color:var(--muted); margin-top:28px;
}}

/* icon badge, same size everywhere */
.badge {{
  width:36px; height:36px; border-radius:10px; flex:0 0 36px;
  display:inline-flex; align-items:center; justify-content:center;
}}

/* verdict card */
.vrow {{ display:flex; align-items:center; gap:12px; }}
.vname {{ font-size:12.5px; font-weight:600; color:var(--muted); letter-spacing:.01em; }}
.vverdict {{ font-size:22px; font-weight:700; letter-spacing:-.01em; line-height:1.25; }}
.barrow {{ display:flex; align-items:center; gap:10px; margin-top:14px; }}
.bar {{ flex:1; height:10px; border-radius:999px; background:#E5EAF3; overflow:hidden; }}
.bar-fill {{ height:100%; border-radius:999px; }}
.pct {{
  font-size:13px; color:var(--muted); min-width:54px; text-align:right;
  font-variant-numeric:tabular-nums;
}}

/* chips: always icon + text, never colour alone */
.chip {{
  display:inline-flex; align-items:center; gap:6px;
  padding:4px 10px; border-radius:999px;
  font-size:13px; font-weight:600; line-height:1.4;
}}
.chip svg {{ flex:0 0 14px; }}

/* 3-step row in the attack demo */
.step {{
  background:#fff; border:1px solid var(--border); border-radius:16px;
  padding:18px; box-shadow:0 2px 10px rgba(15,23,42,.05); height:100%;
  border-left:4px solid var(--primary);
}}
.step-head {{ display:flex; align-items:center; gap:10px; margin-bottom:12px; }}
.step-title {{ font-size:15px; font-weight:700; color:var(--text); }}

/* stat cards in Results */
.stat {{
  background:#fff; border:1px solid var(--border); border-radius:16px;
  padding:16px 18px; box-shadow:0 2px 10px rgba(15,23,42,.05); height:100%;
}}
.stat-head {{ display:flex; align-items:center; gap:10px; }}
.stat-label {{
  font-size:11.5px; color:#334155; font-weight:700; letter-spacing:.05em;
  text-transform:uppercase; line-height:1.35;
}}
.stat-value {{ font-size:30px; font-weight:800; letter-spacing:-.02em; margin-top:12px; }}

/* ---------- Streamlit widgets ---------- */
[data-testid="stImage"] img {{ border-radius:12px; border:1px solid var(--border); }}
[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; }}

/* tabs as a white pill bar, active tab filled blue */
.stTabs [data-baseweb="tab-list"] {{
  gap:6px; background:#fff; border:1px solid var(--border); border-radius:14px;
  padding:6px; box-shadow:0 2px 10px rgba(15,23,42,.05);
}}
.stTabs [data-baseweb="tab"] {{
  flex:1; justify-content:center; padding:10px 14px; border-radius:10px;
  font-size:15px; font-weight:600; color:#334155;
}}
.stTabs [data-baseweb="tab"][aria-selected="true"] {{ background:var(--primary); color:#fff; }}
.stTabs [data-baseweb="tab"][aria-selected="true"] * {{ color:#fff !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{
  display:none !important;
}}
.stTabs [data-baseweb="tab-panel"] {{ padding-top:22px; }}

[data-testid="stExpander"] details {{
  border:1px solid var(--border) !important; border-radius:14px !important;
  background:#fff; box-shadow:0 2px 10px rgba(15,23,42,.04);
}}
[data-testid="stExpander"] summary {{ font-weight:600; }}
.stButton button {{ border-radius:12px; font-weight:600; }}
.stButton button[kind="primary"] {{
  width:100%; padding:12px 18px; font-size:16px; background:var(--primary);
  border-color:var(--primary);
}}
/* segmented controls: soft grey track, white selected segment */
[data-testid="stButtonGroup"] button {{ border-radius:10px !important; font-weight:600; }}

/* centred before/after pair in the attack demo */
.centred {{ text-align:center; }}
/* Streamlit wraps a fixed-width image in several wrappers that are all as narrow as the
   image, so it sits left in a wider column. Stretch the whole chain to the column width
   and let flex centre the picture. */
.st-key-card_attack_images [data-testid="stFullScreenFrame"],
.st-key-card_attack_images [data-testid="stFullScreenFrame"] > div,
.st-key-card_attack_images [data-testid="stImage"],
.st-key-card_attack_images [data-testid="stImageContainer"] {{
  width:100% !important;
  display:flex !important;
  flex-direction:column !important;   /* Streamlit stacks these vertically ... */
  align-items:center !important;      /* ... so horizontal centring is align-items */
  justify-content:center !important;
}}

/* scope note under the header: informative, not alarming */
.scope {{
  display:flex; gap:14px; align-items:flex-start;
  background:var(--surface); border:1px solid #D6DEEF; border-radius:16px;
  padding:16px 20px;
}}
.scope-title {{
  font-size:12.5px; font-weight:700; letter-spacing:.06em; text-transform:uppercase;
  color:var(--primary); margin:8px 0 6px;
}}
/* amber caveat box (shrunk-image warning) */
.caveat {{
  display:flex; gap:12px; align-items:flex-start; margin-top:14px;
  background:#FFF7ED; border:1px solid #FED7AA; border-radius:14px; padding:14px 16px;
  font-size:13.5px; color:#334155; line-height:1.55;
}}
.caveat-title {{
  font-size:12px; font-weight:700; letter-spacing:.06em; text-transform:uppercase;
  color:var(--danger); margin-bottom:2px;
}}
.scope ul {{ margin:0; padding-left:18px; font-size:13.5px; color:var(--muted); line-height:1.6; }}
.scope b {{ color:var(--text); font-weight:600; }}

/* ---------- responsive: stack columns on narrow screens ---------- */
@media (max-width: 760px) {{
  [data-testid="stHorizontalBlock"] {{ flex-direction:column !important; }}
  [data-testid="stColumn"] {{ width:100% !important; flex:1 1 100% !important; }}
  .h1 {{ font-size:25px; }}
  .block-container, [data-testid="stMainBlockContainer"] {{
    padding-left:16px !important; padding-right:16px !important;
  }}
}}
</style>
"""


# ============================================================ HTML builders
def chip_html(text, accent, tint, icon_name):
    """A small pill with an icon and a word -- never colour on its own."""
    return (f'<span class="chip" style="background:{tint};color:{accent}">'
            f'{icon_svg(icon_name, accent, 14)}{text}</span>')


def verdict_card_html(name, verdict, accent, tint, icon_name, pct, tag="", tag_grey=False,
                      bar_label="Confidence", marker=None, foot=""):
    """Tag + verdict chip on top, model name, then a labelled bar.

    marker: optional position (0-100) of a threshold line drawn on the bar.
    """
    marker_html = (f'<div class="marker" style="left:{marker:.1f}%"></div>'
                   if marker is not None else "")
    foot_html = f'<div class="barfoot">{foot}</div>' if foot else ""
    return (
        f'<div class="card">'
        f'  <div class="card-top">'
        f'    <span class="tag{" grey" if tag_grey else ""}">{tag}</span>'
        f'    {chip_html(verdict, accent, tint, icon_name)}'
        f'  </div>'
        f'  <div class="card-title">{name}</div>'
        f'  <div class="barlabel"><span>{bar_label}</span><b>{pct:.1f}%</b></div>'
        f'  <div class="barwrap">'
        f'    <div class="bar"><div class="bar-fill" '
        f'         style="width:{pct:.1f}%;background:{accent}"></div></div>'
        f'    {marker_html}'
        f'  </div>'
        f'  {foot_html}'
        f'</div>'
    )


def step_html(title, icon_name, accent, tint, chip_text, chip_accent, chip_tint, chip_icon):
    """One of the three steps in the attack demo: icon, title, pass/fail chip."""
    return (
        f'<div class="step" style="border-left-color:{chip_accent}">'
        f'  <div class="step-head">'
        f'    <span class="badge" style="background:{tint}">{icon_svg(icon_name, accent)}</span>'
        f'    <span class="step-title">{title}</span>'
        f'  </div>'
        f'  {chip_html(chip_text, chip_accent, chip_tint, chip_icon)}'
        f'</div>'
    )


def stat_html(label, value, icon_name, accent, tint, value_color=None):
    """value_color defaults to the icon's accent; pass TEXT for a neutral figure."""
    return (
        f'<div class="stat">'
        f'  <div class="stat-head">'
        f'    <span class="badge" style="background:{tint}">{icon_svg(icon_name, accent)}</span>'
        f'    <div class="stat-label">{label}</div>'
        f'  </div>'
        f'  <div class="stat-value" style="color:{value_color or accent};'
        f'{"font-size:21px;white-space:nowrap" if "/" in value else ""}">{value}</div>'
        f'</div>'
    )


# ============================================================ load models once
@st.cache_resource(show_spinner="Loading the classifier, the CNN and the attack detectors ...")
def load_everything():
    """Loaded once and kept in memory, so the page stays fast."""
    classifier = p4.load_mlp_classifier()
    cnn = load_cnn()

    detectors = {}
    for name in DETECTORS.values():
        try:
            pipe, cols = p4.load_detector(name)
            detectors[name] = {"pipe": pipe, "cols": cols,
                               "matched": p4.matched_threshold(name)}
        except FileNotFoundError:
            pass
    return classifier, cnn, detectors


# ============================================================ small helpers
def to_tensor(img32):
    """PIL 32x32 image -> tensor of shape (1, 3, 32, 32) with pixels in [0, 1]."""
    arr = np.asarray(img32, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def to_pil(x):
    """Tensor (1,3,32,32) in [0,1] -> PIL image, for showing on the page."""
    arr = (x[0].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


@torch.no_grad()
def classify(model, x):
    """Returns (label text, probability of that label, P(REAL))."""
    probs = F.softmax(model(x.to(DEVICE)), dim=1)[0].cpu().numpy()
    best = int(probs.argmax())
    return CLASS_NAMES[best], float(probs[best]), float(probs[1])


def detector_settings(detectors):
    """(detector name, threshold) chosen above the tabs. Defaults: v2-LR, matched."""
    label = st.session_state.get("det_choice") or next(iter(DETECTORS))
    name = DETECTORS[label]
    if name not in detectors:
        return None, None
    thr_label = st.session_state.get("thr_choice") or THRESHOLDS[0]
    thr = detectors[name]["matched"] if thr_label == THRESHOLDS[0] else 0.5
    return name, thr


def check_for_attack(detectors, name, thr, classifier, x):
    """Returns P(attacked) from the chosen detector, or None if it is not available.

    The 11 features are read off the final classifier, exactly as in Phase 4c.
    """
    if name is None:
        return None
    feats = extract_features_v2(classifier, x, bs=1)
    d = detectors[name]
    return float(d["pipe"].predict_proba(feats[:, d["cols"]])[0, 1])


def real_fake_card(name, label, prob, tag="", tag_grey=False):
    """REAL -> green shield, FAKE -> red bot."""
    if label == "REAL":
        return verdict_card_html(name, "REAL", SUCCESS, SUCCESS_TINT, "shield_check", prob * 100,
                                 tag, tag_grey)
    return verdict_card_html(name, "FAKE", DANGER, DANGER_TINT, "bot", prob * 100,
                             tag, tag_grey)


def detector_card(p_att, thr, name="v2-LR"):
    """The bar is the detector's score; the dark line on it is the threshold."""
    title = f"Attack detector ({name})"
    if p_att is None:
        return verdict_card_html("Attack detector", "Unavailable", MUTED, SURFACE, "scan", 0,
                                 "Attack detector")
    foot = f'<span>0%</span><span>Threshold: {thr * 100:.2f}%</span><span>100%</span>'
    if p_att > thr:
        return verdict_card_html(title, "Suspicious", WARNING, WARNING_TINT, "shield_alert",
                                 p_att * 100, "Attack detector", bar_label="Attack score",
                                 marker=thr * 100, foot=foot)
    return verdict_card_html(title, "Clean", SUCCESS, SUCCESS_TINT, "shield_check",
                             p_att * 100, "Attack detector", bar_label="Attack score",
                             marker=thr * 100, foot=foot)


def score_caption(p_att, thr):
    if p_att is None:
        return ""
    return (f'<div class="cap">Detector score {p_att * 100:.2f}%; it flags an image '
            f'above {thr * 100:.2f}% (the dark line on the bar).</div>')


# ============================================================ input
def choose_image():
    """Demo image or upload. Defaults to the first demo image so the page is never empty."""
    demo_dir = APP_DIR / "demo_images"
    demo_files = sorted(demo_dir.glob("*.png")) if demo_dir.exists() else []

    st.markdown('<div class="sect">Choose an image</div>', unsafe_allow_html=True)

    options = ["Demo images", "Upload"] if demo_files else ["Upload"]
    mode = st.segmented_control("Source", options, default=options[0],
                                label_visibility="collapsed")
    mode = mode or options[0]                     # segmented_control can return None

    if mode == "Demo images":
        picked = st.selectbox("Demo image", [f.name for f in demo_files],
                              label_visibility="collapsed")
        return Image.open(demo_dir / picked).convert("RGB"), picked

    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"],
                                label_visibility="collapsed")
    if uploaded is not None:
        return Image.open(uploaded).convert("RGB"), uploaded.name
    return None, None


def choose_detector(nums):
    """The detector and its threshold, shared by both tabs."""
    st.markdown('<div class="sect">Attack detector</div>', unsafe_allow_html=True)
    if True:                     # stacked, so the buttons fit in the half-width card
        st.segmented_control("Detector", list(DETECTORS), default=next(iter(DETECTORS)),
                             key="det_choice")
        st.segmented_control("Threshold", THRESHOLDS, default=THRESHOLDS[0],
                             key="thr_choice",
                             help=f"Matched: the line that flags {pct(nums['fpr_matched'])} of "
                                  f"clean CIFAKE images, the fair comparison point in Tables "
                                  f"M-O. It lets fewer adaptive attacks through than 0.5 "
                                  f"({pct(nums['n2_matched'])} vs {pct(nums['n2_05'])}, "
                                  f"Table N2), but flags {pct(nums['downup_matched'], 0)} of "
                                  f"clean images that were resized, against "
                                  f"{pct(nums['downup_05'], 0)} at 0.5 (Table M2).")


# ============================================================ tab: Analyze
def tab_analyze(classifier, cnn, detectors, original, img32, x, nums):
    left, right = st.columns([5, 6], gap="large")

    with left:
        with st.container(border=True, key="card_image"):
            st.markdown('<div class="card-top"><span style="font-size:18px;font-weight:700">'
                        'Image</span><span class="tag">32x32 model input</span></div>',
                        unsafe_allow_html=True)
            st.write("")
            a, b = st.columns(2, gap="small")
            with a:
                st.image(original, width='stretch')
                st.markdown('<div class="cap centred">Original</div>', unsafe_allow_html=True)
            with b:
                st.image(img32.resize((256, 256), Image.NEAREST), width='stretch')
                st.markdown('<div class="cap centred">Model input (32x32)</div>',
                            unsafe_allow_html=True)
            st.markdown(f'<div class="cap">Uploaded size: {original.size[0]} x '
                        f'{original.size[1]} pixels</div>', unsafe_allow_html=True)

        # the JPEG toggle comes before the verdicts in the layout; its value is read first
        with st.container(border=True, key="card_jpeg"):
            st.toggle(f"Re-save as JPEG (quality {JPEG_QUALITY}) first", key="jpeg_toggle",
                      help="JPEG compression wipes out much of an attack's fine-grained noise. "
                           "It also hides the attack from the detector, which reads that same "
                           "noise (Table N, part 1).")
            st.markdown('<div class="cap" style="margin-top:0">Removes much of an attack\'s '
                        'fine noise before the models see the image.</div>',
                        unsafe_allow_html=True)
        use_jpeg = st.session_state.get("jpeg_toggle", False)
        x_used = jpeg_resave(x, quality=JPEG_QUALITY) if use_jpeg else x

        if original.size != (32, 32):
            st.markdown(
                f'<div class="caveat">{icon_svg("shield_alert", DANGER)}<div>'
                f'<div class="caveat-title">Outside the detector\'s scope</div>'
                f'This image was shrunk from {original.size[0]} x '
                f'{original.size[1]} to 32x32. That is outside what the detector was built '
                f'for: at the default threshold it flagged '
                f'{pct(nums["gen_matched"], 1)} of clean photos shrunk this way (Table M2), '
                f'so a "Suspicious" verdict here is most likely a false alarm.</div></div>',
                unsafe_allow_html=True)

    with right:
        st.markdown('<div class="sect">Verdicts</div>', unsafe_allow_html=True)

        name, thr = detector_settings(detectors)
        label, prob, _ = classify(classifier, x_used)
        label_cnn, prob_cnn, _ = classify(cnn, x_used)
        p_att = check_for_attack(detectors, name, thr, classifier, x_used)

        cards = real_fake_card("CLIP ViT-B/32 + MLP head", label, prob, "Final classifier")
        cards += real_fake_card("CNN (minor project)", label_cnn, prob_cnn, "Baseline",
                                tag_grey=True)
        cards += detector_card(p_att, thr if thr is not None else 0.5, name)
        st.markdown(cards, unsafe_allow_html=True)
        st.markdown(score_caption(p_att, thr), unsafe_allow_html=True)

        if use_jpeg:
            st.markdown('<div class="cap">JPEG re-save is on -- verdicts above are for the '
                        're-compressed image.</div>', unsafe_allow_html=True)


# ============================================================ tab: Attack demo
def tab_attack(classifier, detectors, x, image_key, nums):
    with st.container(border=True, key="card_attack"):
        st.markdown('<div class="card-top"><span style="font-size:18px;font-weight:700">'
                    'Run an attack</span><span class="tag">L&infin; budget</span></div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns([3, 2], gap="medium")
        with c1:
            attack = st.segmented_control("Attack", list(ATTACK_BUILDERS), default="PGD",
                                          key="attack_choice") or "PGD"
        with c2:
            e = st.segmented_control("Budget (eps, out of 255)", EPS_CHOICES, default=8,
                                     format_func=lambda v: f"{v}/255", key="eps_choice") or 8
        st.markdown(
            f'<div class="scope" style="padding:12px 16px">'
            f'{icon_svg("info", PRIMARY, 18)}<div class="sub" style="font-size:14px">'
            f'{ATTACK_NOTES[attack]} Every pixel moves by at most {e} grey '
            f'levels out of 255. In the experiments 10-step PGD drove this classifier to '
            f'{pct(nums["clf_pgd8"], 1)} accuracy (Table H).</div></div>',
            unsafe_allow_html=True)
        st.write("")

        # Streamlit reruns the script on every interaction, so the attacked image is kept in
        # session state. It is cleared whenever the image, the attack or the budget changes.
        run_key = (image_key, attack, e)
        if st.session_state.get("attack_for") != run_key:
            st.session_state.pop("attack_x_adv", None)
            st.session_state["attack_for"] = run_key

        if st.button(f"Run {attack} (eps = {e}/255)", icon=":material/play_arrow:",
                     type="primary"):
            with st.spinner("Attacking ..."):
                # attack away from whatever the classifier currently predicts
                with torch.no_grad():
                    current = classifier(x.to(DEVICE)).argmax(1)
                atk = ATTACK_BUILDERS[attack](classifier, e / 255)
                st.session_state["attack_x_adv"] = atk(x.to(DEVICE), current).detach().cpu()

    x_adv = st.session_state.get("attack_x_adv")
    if x_adv is None:
        st.markdown('<div class="cap">Press the button to attack the selected image.</div>',
                    unsafe_allow_html=True)
        return

    name, thr = detector_settings(detectors)
    before_label, before_prob, _ = classify(classifier, x)
    after_label, after_prob, _ = classify(classifier, x_adv)
    jpeg_label, _, _ = classify(classifier, jpeg_resave(x_adv, quality=JPEG_QUALITY))
    max_change = (x_adv - x).abs().max().item() * 255

    st.write("")
    st.markdown('<div class="sect">Before and after</div>', unsafe_allow_html=True)
    # narrower centred container so Before and After sit close together, not at the edges
    with st.container(border=True, key="card_attack_images"):
        _, c1, c2, _ = st.columns([1, 2, 2, 1], gap="small")
        for col, title, img, lab, pr in [(c1, "Before", x, before_label, before_prob),
                                         (c2, "After", x_adv, after_label, after_prob)]:
            with col:
                st.markdown(f'<div class="vname centred">{title}</div>',
                            unsafe_allow_html=True)
                st.image(to_pil(img).resize((200, 200), Image.NEAREST), width=200)
                acc, tint, ic = ((SUCCESS, SUCCESS_TINT, "shield_check") if lab == "REAL"
                                 else (DANGER, DANGER_TINT, "bot"))
                st.markdown(f'<div class="centred">'
                            f'{chip_html(f"{lab} &middot; {pr * 100:.1f}%", acc, tint, ic)}'
                            f'</div>', unsafe_allow_html=True)

    if max_change < 0.5:
        st.markdown(f'<div class="cap">{attack} found no change within its budget that '
                    f'alters the verdict, so it returned the image untouched. This image is '
                    f'very confidently classified; try a larger budget.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="cap">Largest change to any pixel: {max_change:.1f} out of '
                    f'255 -- at real 32x32 size the change is subtle; enlarged, as here, some '
                    f'grain is visible. At 2/255 it is practically invisible.</div>',
                    unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="sect">Pipeline</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3, gap="medium")

    with s1:
        flipped = after_label != before_label
        st.markdown(step_html(
            "1 &middot; Attack", "target", PRIMARY, PRIMARY_TINT,
            f"Verdict flipped to {after_label}" if flipped else f"Still {after_label}",
            DANGER if flipped else SUCCESS, DANGER_TINT if flipped else SUCCESS_TINT,
            "arrow_left_right"), unsafe_allow_html=True)

    with s2:
        p_adv = check_for_attack(detectors, name, thr, classifier, x_adv)
        if p_adv is None:
            st.markdown(step_html("2 &middot; Detector", "scan", MUTED, SURFACE,
                                  "Unavailable", MUTED, SURFACE, "circle_x"),
                        unsafe_allow_html=True)
        elif flipped:
            # the attack worked, so this is a real hit or a real miss (as in Table L,
            # which scores the detector on successful attacks only)
            caught = p_adv > thr
            st.markdown(step_html(
                f"2 &middot; Detector ({name})", "scan", PRIMARY, PRIMARY_TINT,
                f"{'Caught' if caught else 'Missed'} &middot; score {p_adv * 100:.1f}%",
                SUCCESS if caught else DANGER, SUCCESS_TINT if caught else DANGER_TINT,
                "circle_check" if caught else "circle_x"), unsafe_allow_html=True)
        else:
            # the attack failed, so there is nothing to catch or miss: report neutrally
            flagged = p_adv > thr
            st.markdown(step_html(
                f"2 &middot; Detector ({name})", "scan", PRIMARY, PRIMARY_TINT,
                f"{'Flagged' if flagged else 'Not flagged'} &middot; score {p_adv * 100:.1f}%",
                MUTED, SURFACE, "scan"), unsafe_allow_html=True)

    with s3:
        repaired = jpeg_label == before_label
        st.markdown(step_html(
            "3 &middot; JPEG re-save", "wrench", PRIMARY, PRIMARY_TINT,
            f"{'Repaired' if repaired else 'Not repaired'} &middot; {jpeg_label}",
            SUCCESS if repaired else DANGER, SUCCESS_TINT if repaired else DANGER_TINT,
            "circle_check" if repaired else "circle_x"), unsafe_allow_html=True)

    st.markdown(
        f'<div class="scope" style="margin-top:18px">'
        f'<span class="badge" style="background:{PRIMARY_TINT}">{icon_svg("info", PRIMARY)}'
        f'</span><div><div class="scope-title">Honest note</div>'
        f'<div class="sub" style="font-size:14px">These attacks do not know the detector '
        f'exists. One that does can get past it: a 100-step adaptive attack fooled both the '
        f'classifier and v2-LR on {pct(nums["n2_matched"])} of images at the matched '
        f'threshold and {pct(nums["n2_05"])} at 0.5 (Table N2).</div></div></div>',
        unsafe_allow_html=True)


# ============================================================ tab: Results
OLD_CLASSIFIER = ("Measured on the original classifier, CLIP ViT-B/32 + logistic regression "
                  "(94.95%). Phase 3 replaced it with the MLP head; Tables G onward use the "
                  "final models.")

RESULT_TITLES = {
    "table_a_clean_accuracy.csv": "Table A - Clean accuracy on the 20,000 CIFAKE test images",
    "table_b_attack_accuracy.csv": "Table B - Accuracy under FGSM and PGD",
    "table_b_cnn_strong_pgd.csv": "Table B (check) - CNN under stronger PGD, 50 steps and 5 restarts",
    "table_c_attack_detector.csv": "Table C - First attack detector, trained on FGSM only",
    "table_d_genimage.csv": "Table D - Unseen generators (GenImage)",
    "table_d_auroc.csv": "Table D (threshold-free) - AUROC per generator on GenImage",
    "table_e_jpeg_defense.csv": "Table E - JPEG re-compression as a defence",
    "table_f_adaptive_attack.csv": "Table F - Adaptive BPDA attack against the JPEG defence",
    "table_e2_jpeg_defense_mlp.csv": "Table E2 - JPEG defence on the final classifier",
    "table_f2_adaptive_attack_mlp.csv": "Table F2 - Adaptive BPDA attack on JPEG + the final classifier",
    "table_g_improved_models.csv": "Table G - Improved classifiers (the final one is CLIP B/32 + MLP head)",
    "table_g_mcnemar.csv": "Table G (tests) - McNemar comparisons between classifiers",
    "table_h_phase3_attacks.csv": "Table H - Improved classifiers under FGSM and PGD",
    "table_i_phase3_genimage.csv": "Table I - Improved classifiers on unseen generators",
    "table_j_phase3_summary.csv": "Table J - Classifier summary: accuracy, robustness, generalisation",
    "table_k_detector_v1_mlp.csv": "Table K - Detector v1 rebuilt on the final classifier",
    "table_k_fpr_clean.csv": "Table K (false alarms) - v1 on clean images",
    "table_k_weights.csv": "Table K (weights) - what detector v1 relies on",
    "table_l_unseen_attacks.csv": "Table L - Detector v1 on four unseen attacks",
    "table_m_detector_v2.csv": "Table M - Detector v2 on all 18 attack sets",
    "table_m_fpr.csv": "Table M (false alarms) - v1 vs v2 on clean images",
    "table_m_importance.csv": "Table M (importance) - which of v2's 11 features matter",
    "table_m_saturation.csv": "Table M (saturation test) - why v1 struggled on FGSM",
    "table_m2_deployment_check.csv": "Table M2 - False alarms on compressed and resized clean images",
    "table_m3_detection.csv": "Table M3 - Detector v3 (trained on processed images): detection",
    "table_m3_false_alarms.csv": "Table M3 - Detector v3: false alarms",
    "table_m3_weights.csv": "Table M3 (weights) - detector v3",
    "table_m4_detection.csv": "Table M4 - Detector v4 (adds GenImage-train photos): detection",
    "table_m4_false_alarms.csv": "Table M4 - Detector v4: false alarms",
    "table_m4_weights.csv": "Table M4 (weights) - detector v4",
    "table_m4_provenance.csv": "Table M4 (provenance) - v4's training photos, checked for overlap",
    "table_n_adaptive.csv": "Table N - Detector-aware attacks (q75 evasion and 10-step BPDA)",
    "table_n_q75.csv": "Table N, part 1 - PGD, then saved as JPEG q75",
    "table_n_bpda.csv": "Table N, part 2 - 10-step BPDA PGD aimed at v2-LR",
    "table_n2_orthogonal.csv": "Table N2 - 100-step orthogonal attack aimed at v2-LR",
    "table_n_counts.csv": "Tables N and N2 (counts) - images the classifier got right, for the CIs",
    "table_n_wilson_ci.csv": "Tables N and N2 (95% CIs) - Wilson interval of every v2-LR fools-both rate",
    "table_o_seeds.csv": "Table O - Detector v2-LR over 3 train/test splits (mean +- std)",
    "table_o_per_seed.csv": "Table O (per seed) - every split separately",
    "table_paired_tests.csv": "Paired tests - McNemar comparisons and the CLIP class margin",
    "bootstrap_ci.csv": "95% bootstrap confidence intervals for Tables A and D",
    "detector_fpr_full_test.csv": "First detector's false-positive rate on all 20,000 clean images",
    "duplicate_test_images.csv": "CIFAKE test images that also appear in the training set",
}

# Footnotes the CSV itself cannot carry.
RESULT_NOTES = {
    "table_b_attack_accuracy.csv":
        "The CNN's PGD columns here are the 10-step, single-start attack. The paper and "
        "the report print the stronger 50-step, 5-restart figures instead (48.85 / 9.10 / "
        "0.35%) -- see Table B (check) below.",
    "duplicate_test_images.csv":
        "378 of the 20,000 test images are byte-identical to a training image, which comes "
        "from CIFAKE itself. Removing them moves the CNN by -0.07 points and CLIP by -0.02, "
        "both far inside the confidence intervals in Table A.",
    "table_c_attack_detector.csv": OLD_CLASSIFIER,
    "table_e_jpeg_defense.csv": OLD_CLASSIFIER,
    "table_f_adaptive_attack.csv": OLD_CLASSIFIER,
    "detector_fpr_full_test.csv": OLD_CLASSIFIER,
    "table_n2_orthogonal.csv":
        "80 held-out images at eps 8/255. 'Fools BOTH' counts images the classifier got "
        "right before the attack and wrong after it, that the detector did not flag.",
    "table_o_per_seed.csv":
        "The twelve Phase 4b attack sets exist only for seed 42's held-out half, so seeds "
        "43 and 44 score them on about 500 images instead of 1,000.",
}

RESULT_ORDER = list(RESULT_TITLES)      # the order above: A to F, then G to O


def result_sort_key(path):
    """Known tables in RESULT_ORDER order; anything new goes after, alphabetically."""
    if path.name in RESULT_ORDER:
        return (0, RESULT_ORDER.index(path.name), "")
    return (1, 0, path.name)


def format_table(df):
    """Percentage columns to 2 decimals, other floats to 3 (AUROC needs the precision)."""
    fmts = {c: ("{:.2f}" if "%" in c else "{:.3f}")
            for c in df.columns if df[c].dtype.kind == "f"}
    return df.style.format(fmts) if fmts else df


def tab_results(nums):
    # plain accuracies stay neutral; colour is reserved for findings that need attention
    stats = [
        ("Classifier accuracy (CLIP + MLP)", pct(nums["clf_acc"]), "shield_check",
         SUCCESS, SUCCESS_TINT, TEXT),
        ("CNN accuracy (minor project)", pct(nums["cnn_acc"]), "cpu",
         PRIMARY, PRIMARY_TINT, TEXT),
        ("Classifier under PGD 8/255", pct(nums["clf_pgd8"], 1), "trending_down",
         DANGER, DANGER_TINT, None),
        ("False alarms, clean CIFAKE", f'{pct(nums["fpr_matched"])} / {pct(nums["fpr_05"])}',
         "activity", WARNING, WARNING_TINT, None),
        ("Evaded by adaptive attack", f'{pct(nums["n2_matched"])} / {pct(nums["n2_05"])}',
         "target", DANGER, DANGER_TINT, None),
    ]
    st.markdown('<div class="sect">Key results</div>', unsafe_allow_html=True)
    for col, (label, value, ic, acc, tint, vcol) in zip(st.columns(5, gap="small"), stats):
        with col:
            st.markdown(stat_html(label, value, ic, acc, tint, vcol), unsafe_allow_html=True)
    st.markdown('<div class="cap">Where two numbers are shown: matched threshold (the '
                'default) / 0.5 threshold.</div>', unsafe_allow_html=True)

    # optional figures, in a 2-column grid, skipped quietly if the folder is absent
    fig_dir = RES / "figures"
    if fig_dir.exists():
        images = sorted(p for p in fig_dir.iterdir()
                        if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if images:
            st.write("")
            st.markdown('<div class="sect">Figures</div>', unsafe_allow_html=True)
            for i in range(0, len(images), 2):
                for col, p in zip(st.columns(2, gap="medium"), images[i:i + 2]):
                    with col, st.container(border=True, key=f"card_fig_{p.stem}"):
                        st.markdown(f'<span class="tag">Figure {images.index(p) + 1}</span>',
                                    unsafe_allow_html=True)
                        st.image(str(p), caption=p.stem.replace("_", " "), width='stretch')

    csvs = sorted(RES.glob("*.csv"), key=result_sort_key) if RES.exists() else []
    st.write("")
    st.markdown('<div class="sect">Tables</div>', unsafe_allow_html=True)
    if not csvs:
        st.markdown('<div class="cap">No result tables yet -- run the step scripts.</div>',
                    unsafe_allow_html=True)
        return

    for path in csvs:
        title = RESULT_TITLES.get(path.name, path.stem.replace("_", " ").title())
        with st.expander(title):
            try:
                st.dataframe(format_table(pd.read_csv(path)),
                             width='stretch', hide_index=True)
                if path.name in RESULT_NOTES:
                    st.markdown(f'<div class="cap">{RESULT_NOTES[path.name]}</div>',
                                unsafe_allow_html=True)
            except Exception as exc:               # a half-written CSV should not crash
                st.markdown(f'<div class="cap">Could not read {path.name}: {exc}</div>',
                            unsafe_allow_html=True)


# ============================================================ page
def scope_note_html(nums):
    """The three things a visitor must know before trusting a verdict. Calm, not alarming."""
    return (
        f'<div class="scope">'
        f'  <span class="badge" style="background:{PRIMARY_TINT}">'
        f'{icon_svg("info", PRIMARY)}</span>'
        f'  <div>'
        f'    <div class="scope-title">Where this detector can be trusted</div>'
        f'    <ul>'
        f'      <li>It was built for <b>natively low-resolution images</b> (32x32, like '
        f'CIFAKE), and is accurate there.</li>'
        f'      <li><b>Photos shrunk down to 32x32 may raise false alarms</b>, even when '
        f'clean: {pct(nums["gen_matched"], 1)} of clean GenImage photos were flagged at the '
        f'default threshold.</li>'
        f'      <li><b>An attacker who knows about the detector can evade it</b>: a 100-step '
        f'adaptive attack got past it on {pct(nums["n2_matched"])} of images '
        f'({pct(nums["n2_05"])} at the 0.5 threshold).</li>'
        f'      <li><b>The default threshold is a trade-off.</b> It resists adaptive attacks '
        f'far better than 0.5, but flags {pct(nums["downup_matched"], 0)} of clean images '
        f'that were resized (32 -> 24 -> 32), against {pct(nums["downup_05"], 0)} at 0.5 '
        f'(Table M2): fewer evasions, more false alarms on processed images.</li>'
        f'    </ul>'
        f'  </div>'
        f'</div>'
    )


# Everything that draws the page lives in main(). Streamlit runs this file with
# __name__ == "__main__", so the page still renders normally -- but the helpers above
# can also be imported and tested without drawing anything.
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    nums = headline_numbers()

    st.markdown(
        f'<div class="topbar">'
        f'  <span class="logo">{icon_svg("shield_check", "#FFFFFF", 26)}</span>'
        f'  <div>'
        f'    <div class="h1">{TITLE}</div>'
        f'    <div class="sub">Detecting adversarial attacks on an AI-generated-image '
        f'classifier, from a single image with no clean original. The classifier underneath '
        f'-- frozen CLIP ViT-B/32 with a small MLP head -- is the thing being attacked.</div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(scope_note_html(nums), unsafe_allow_html=True)
    st.write("")

    classifier, cnn, detectors = load_everything()
    if not detectors:
        st.warning("No detector files found in `results/phase4/` -- run "
                   "`python phase4_c_detector_v2.py` to create them. Everything else works.",
                   icon=":material/warning:")

    c_img, c_det = st.columns(2, gap="medium")
    with c_img, st.container(border=True, key="card_choose_image"):
        original, name = choose_image()
    with c_det, st.container(border=True, key="card_choose_detector"):
        choose_detector(nums)
    st.write("")

    tab1, tab2, tab3 = st.tabs([":material/image_search: Analyze",
                                ":material/bolt: Attack demo",
                                ":material/bar_chart: Results"])

    if original is None:
        with tab1:
            st.markdown('<div class="cap">Upload an image to begin.</div>',
                        unsafe_allow_html=True)
        with tab2:
            st.markdown('<div class="cap">Select an image first.</div>', unsafe_allow_html=True)
        with tab3:
            tab_results(nums)
    else:
        # ---- prepare the image: centre-crop to a square, shrink to 32x32 ----
        img32 = to_32x32(original)        # the project's own function, same as Step 1
        x = to_tensor(img32)

        with tab1:
            tab_analyze(classifier, cnn, detectors, original, img32, x, nums)
        with tab2:
            tab_attack(classifier, detectors, x, name, nums)
        with tab3:
            tab_results(nums)

    # ---- limitations last, so the page opens on the demo, not on caveats ----
    st.write("")
    st.divider()
    with st.expander("Limitations", icon=":material/info:"):
        st.markdown(
            "- The models were trained on **CIFAKE**, which is **32x32 pixels**. Every image "
            "is shrunk to 32x32 first, so almost all detail is thrown away.\n"
            f"- On images from generators it never saw, the classifier scored "
            f"**{pct(nums['clf_genimage'])}**, which is close to guessing (Table J).\n"
            f"- The detector's false-alarm rate on clean CIFAKE images is "
            f"**{pct(nums['fpr_matched'])}** at the default threshold and "
            f"**{pct(nums['fpr_05'])}** at 0.5. Those numbers hold **only for CIFAKE**. "
            f"Resizing a clean image raises it: a 32 -> 24 -> 32 round trip was flagged "
            f"{pct(nums['downup_matched'])} of the time, and clean GenImage photos "
            f"{pct(nums['gen_matched'])} at the default threshold and "
            f"{pct(nums['gen_05'])} at 0.5 (Table M2). Two attempts to fix this by "
            f"retraining did not succeed (Tables M3, M4).\n"
            f"- Under attack the classifier is fragile: 10-step PGD at 8/255 drove it to "
            f"**{pct(nums['clf_pgd8'], 1)}** (Table H). Higher accuracy did not buy robustness.\n"
            "- The detector catches attacks that do not know about it. An attacker who does "
            f"can evade it: **{pct(nums['n2_matched'])}** of images got past it at the default "
            f"threshold, **{pct(nums['n2_05'])}** at 0.5 (Table N2, 80 images).\n"
            "- Re-saving an attacked image as JPEG undoes most of the attack, but also hides "
            "it from the detector (Table N, part 1).\n"
            "- Treat this as a demonstration of the method, not as a working fake-image "
            "detector."
        )
    st.markdown('<div class="footer">Frozen CLIP ViT-B/32 + MLP head &middot; '
                'Detector v2-LR</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
