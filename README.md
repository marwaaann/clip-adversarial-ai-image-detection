# Detection of Adversarial Attacks in AI-Generated Images Using a CLIP-Based Model

**B.Tech Major Project**

**Live demo:** [https://clip-adversarial-ai-image-detection-ma8kvq42e8por93n6bwrwg.streamlit.app/](https://clip-adversarial-ai-image-detection-ma8kvq42e8por93n6bwrwg.streamlit.app/) (Streamlit Community Cloud, CPU only;
if it has been idle for a few days, click "Yes, get this app back up" and wait about a minute)

**The main result is a detector for adversarial attacks that needs only the image in
front of it.** Detector **v2-LR** re-runs the classifier on mildly re-compressed,
blurred and resized copies of the suspect image and measures how much its output and
CLIP embedding move. Trained on clean and FGSM images only, at a threshold matched to a
**1.59%** false-alarm rate, it detects **at least 99.28%** of successful attacks from
**five attacks it never saw** (PGD, BIM, MI-FGSM, APGD-CE and the black-box Square
attack), over three data splits. No clean original is required, which is the gap the
minor project could not close.

Its limits are measured as carefully. It is valid only for **native 32×32 images**: at
that threshold it flags 30–41% of resized clean images and up to 100% of downscaled
photographs. And it can be evaded: a 100-step orthogonal attack aimed at it gets
**5.13%** of images past (95% CI 2.01–12.46%), and 29.49% at the default 0.5 threshold.
Detection is one layer of defence, not a guarantee.

The classifier it protects is a frozen **CLIP ViT-B/32 encoder with an MLP head**:
**97.36%** on the 20,000 CIFAKE test images, against 94.53% for the minor project's
CNN. Higher accuracy bought **no** robustness — PGD at ε = 2/255 drives it to 0.00%, and
every attacked CLIP variant stays at 3.10% or below — which is why the attack has to be
recognised rather than withstood.

---

## Key results

**The main result — attack detector v2-LR** (one image, no clean original, trained on FGSM only):

| | Matched threshold (default) | 0.5 threshold |
| --- | --- | --- |
| Successful attacks detected, 5 unseen attacks, 3 seeds | **≥ 99.28%** | ≥ 74.28% (Square at 2/255) |
| False alarms, 19,000 pristine clean CIFAKE images | **1.59%** | 0.00% |
| False alarms, resized clean CIFAKE images | **30–41%** (35.01% for 32→24→32) | 0.40–2.76% |
| False alarms, downscaled photographs (GenImage, Food-101) | **99.74–100.00%** | 94.79–98.67% |
| Fools both classifier and detector: 10-step detector-aware attack | **≤ 0.21%** | ≤ 0.21% |
| Fools both: 100-step orthogonal attack (n = 78) | **5.13%** [2.01, 12.46] | 29.49% [20.52, 40.38] |

The perfect detection figures (100.00%, AUROC 1.000 for four attacks) hold only for
pristine CIFAKE images and attackers who ignore the detector.

**Why the attack has to be detected:**

| Experiment | CNN (minor project) | CLIP + MLP head (final) |
| --- | --- | --- |
| **Clean accuracy**, 20,000 CIFAKE test images | 94.53% | **97.36%** |
| **Under PGD** (ε = 2, 4, 8/255, 10 steps) | 51.65 / 12.35 / 0.70% | **0.00 / 0.00 / 0.00%** |
| **Unseen generators** (7,000 GenImage images) | 53.66% | 53.29% |

| JPEG q75 defence (final classifier) | Result |
| --- | --- |
| Against an unaware attacker | PGD restored to 90.90–96.85%; clean 96.90% → 97.00% |
| Against an adaptive BPDA attacker | holds at 2/255 (96.10%), breaks at 8/255 (51.30%) |

![Clean accuracy against robustness](results/figures/fig7_accuracy_vs_robustness.png)

---

## Overview

The project ran in three stages.

1. **Minor project (before this one):** a small CNN trained from scratch on CIFAKE
   (94.53%). FGSM breaks it. Its attack detector compared the suspect image with the
   clean original and reported 100% detection with no false-alarm rate.
2. **Stage 1 — the linear probe (superseded):** a frozen CLIP ViT-B/32 with a linear
   probe (94.95%), attacked with FGSM and PGD, a four-feature attack detector (v1), and
   a JPEG defence attacked with BPDA. CLIP collapsed under attack, which set the
   direction for everything after. These results are kept and labelled as Stage 1.
3. **Stage 2 — a better classifier:** six alternatives compared on a validation split;
   the MLP head (97.36%) became the final classifier. None was more robust.
4. **Stage 3 — the detector on the final classifier:** v1 lost ground on the sharper
   classifier, so v2-LR was built and tested on four more attacks, on processed clean
   images, over three seeds, and against attacks aimed at it; the JPEG defence was
   re-measured on the final classifier.

**Full write-up:** [`results/ALL_RESULTS.md`](results/ALL_RESULTS.md) — every table, Stage 1
first and labelled, then the final system, with key findings, limitations and future
work. The paper is in [`paper/`](paper/), the report in [`report/`](report/), the slides in
[`presentation/`](presentation/).

---

## Results

Every table is a CSV in [`results/`](results/), reproduced with discussion in
[`results/ALL_RESULTS.md`](results/ALL_RESULTS.md).

| Table | What it answers | File |
| --- | --- | --- |
| **A–F** | Stage 1 (superseded): linear probe, detector v1, GenImage per generator, JPEG + BPDA | `table_a_…` to `table_f_…` |
| **G** | How accurate is every classifier on clean CIFAKE? | [`table_g_improved_models.csv`](results/table_g_improved_models.csv) |
| **H–J** | How do they survive FGSM and PGD, and unseen generators? | [`table_h_phase3_attacks.csv`](results/table_h_phase3_attacks.csv), [`table_j_phase3_summary.csv`](results/table_j_phase3_summary.csv) |
| **K–L** | Detector v1 on the final classifier; four more, unseen attacks | [`table_k_detector_v1_mlp.csv`](results/table_k_detector_v1_mlp.csv), [`table_l_unseen_attacks.csv`](results/table_l_unseen_attacks.csv) |
| **M** | Detector v2-LR | [`table_m_detector_v2.csv`](results/table_m_detector_v2.csv) |
| **M2–M4** | False alarms on processed clean images; variants v3, v4 | [`table_m2_deployment_check.csv`](results/table_m2_deployment_check.csv), [`table_m4_false_alarms.csv`](results/table_m4_false_alarms.csv) |
| **N, N2** | Attacks aimed at the detector, with 95% CIs | [`table_n_adaptive.csv`](results/table_n_adaptive.csv), [`table_n2_orthogonal.csv`](results/table_n2_orthogonal.csv), [`table_n_wilson_ci.csv`](results/table_n_wilson_ci.csv) |
| **O** | v2-LR over three data splits | [`table_o_seeds.csv`](results/table_o_seeds.csv) |
| **E2, F2** | The JPEG defence on the final classifier | [`table_e2_jpeg_defense_mlp.csv`](results/table_e2_jpeg_defense_mlp.csv), [`table_f2_adaptive_attack_mlp.csv`](results/table_f2_adaptive_attack_mlp.csv) |

### Three findings worth highlighting

**The main finding: the detector generalises to attacks it never saw.** Trained on FGSM
alone, v2-LR catches at least 99.28% of successful PGD, BIM, MI-FGSM, APGD-CE and Square
attacks at the matched threshold. A likely explanation is that adversarial noise is
tuned to one exact input, so a mild re-compression disturbs it far more than the image:
the median shift in the classifier's logit margin under JPEG 75 is 0.0581 for clean
images and 75.72 for PGD at 2/255. The earlier four-feature detector read the same shift
on the probability, which the confident MLP head pins near 0 or 1, and caught only
77.01% of FGSM at 8/255.

![Detector v2-LR on unseen attacks](results/figures/fig2_detector_unseen_attacks.png)

**Its scope is native 32×32 images, and its threshold is a trade-off.** Resized clean
images are flagged 30–41% of the time at the matched threshold, and downscaled
photographs almost always. A likely explanation is that the features measure lost fine
detail, which resampling causes too. The 0.5 threshold flags only 2.02% of resized
images, but lets 29.49% of the orthogonal attack through instead of 5.13%.

![False alarms on processed clean images](results/figures/fig8_false_alarms_processed.png)

**Accuracy did not buy robustness.** Raising clean accuracy from 94.95% to 97.36% (and to
97.80% with a fine-tuned encoder) left every attacked CLIP variant at 3.10% or below
under PGD at 2/255, against 51.65% for the CNN. A likely explanation is the narrow class
margin in CLIP's embedding space: the mean FAKE and mean REAL embeddings have cosine
similarity 0.991.

All nine figures are in [`results/figures/`](results/figures/), regenerated by
`make_figures.py` at 300 dpi with every value read from a CSV.

---

## Quick start

Requires Python 3.13 and an NVIDIA GPU (developed on an RTX 3050 Laptop, 4 GB).

```bash
# 1. PyTorch with CUDA support (a plain `pip install torch` gives a CPU-only build)
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.9.0+cu126 torchvision==0.24.0+cu126

# 2. Everything else. requirements-local.txt is the local (GPU) list;
#    requirements.txt is the CPU-only list for the Streamlit Cloud demo
pip install -r requirements-local.txt

# 3. Put the minor project's CNN weights where config.py expects them
#    weights/cnn_model.pth is included in the repository; nothing to do

# 4. Check the GPU is visible
python -c "import torch, open_clip, torchattacks; print(torch.cuda.is_available())"   # True
```

> `torchattacks` pins `requests~=2.25.1`, which downgrades `requests` and can break other
> tools (streamlit, jupyter). Restore it with `pip install "requests==2.31.0"`. The pip
> warning that follows is harmless — the attacks never use `requests`.

To see the project working without running the pipeline, the prototype only needs the
small committed artifacts:

```bash
streamlit run app.py
```

---

## Reproducing everything

Run in this order — each step consumes the previous one's output.

```bash
python step1_download_datasets.py     # CIFAKE 120,000 + GenImage 7,000      (~10 min)
python step2_extract_features.py      # CLIP embeddings                   (~5-25 min)
python step3_train_classifier.py      # trains the linear probe              (~3 min)
python make_table_a.py                # Table A                              (~2 min)
python step4_attacks.py               # Table B, attack subset, adv images   (~30 min)
python check_cnn_pgd.py               # Table B strong-PGD check             (~5 min)
python step5_attack_detector.py       # Table C + attack_detector.joblib     (~4 min)
python check_detector_fpr.py          # full-test false-positive rate        (~10 min)
python step6_genimage_test.py         # Table D                              (~3 min)
python make_table_d_auroc.py          # Table D AUROC columns                (~1 min)
python make_paired_tests.py           # McNemar tests + the CLIP class margin (~3 min)
python check_duplicate_images.py      # repeated test images, and their effect (~2 min)
python make_bootstrap_ci.py           # 95% CIs for Tables A and D           (~10 min)
python step7_jpeg_defense.py          # Table E                              (~3 min)
python step8_adaptive_attack.py       # Table F (resumable)                  (~2 h)

# Phase 3 -- better classifiers (the final one is the CLIP B/32 MLP head)
python improve_a_mlp_head.py          # CLIP B/32 + MLP head                 (~5-10 min)
python improve_b_vitb16.py            # CLIP B/16, logreg and MLP head       (~15-35 min)
python improve_c_finetune.py --arch ViT-B-32-quickgelu --blocks 2   # fine-tuned CLIP (capped at 60 min)
python improve_d_ensemble.py          # CNN + CLIP ensemble                  (~5 min)
python make_table_g.py                # Table G + McNemar, from saved predictions
python improve_f_attacks.py           # Tables H-J: attacks on every model   (~25-40 min)

# Phase 4 -- the attack detector, on the final classifier
python phase4_a_detector_v1.py        # Table K, attacked images for Phase 4  (~20 min)
python phase4_b_more_attacks.py       # Table L: four more, unseen attacks   (~70 min)
python phase4_c_detector_v2.py        # Table M: detector v2-LR              (~15 min)
python phase4_c2_deployment_check.py  # Table M2: false alarms, processed images (~20 min)
python phase4_c3_detector_v3.py       # Table M3: detector v3                (~25 min)
python phase4_c4_detector_v4.py       # Table M4: detector v4 (for the record) (~20 min)
python phase4_d_adaptive.py           # Table N: attacks aimed at the detector (~2.5 h; --probe first)
python phase4_d2_orthogonal.py        # Table N2: 100-step orthogonal attack (~1.5 h; --probe first)
python make_table_n_counts.py         # counts and 95% CIs behind N and N2   (~1 min)
python phase4_e_seeds.py              # Table O: v2-LR over 3 seeds          (resumable)

# Phase 5 -- the JPEG defence on the final classifier, figures and app
python phase5_e2_jpeg_defense.py      # Table E2                             (~5 min; slower if the GPU throttles)
python phase5_f2_bpda.py              # Table F2 (resumable; --probe first)  (~40 min-2 h)
python make_figures.py                # the nine figures                     (~1 min)
python make_demo_images.py            # demo_images/ for the app             (~10 min)
python make_app_screenshots.py        # app screenshots for report and slides (~2 min)
streamlit run app.py                  # the prototype demo
```

Every file in `results/` is produced by one of these commands. Each long script
checkpoints and skips work already done, so it survives an interruption, and the ones
marked `--probe` can time a few real batches first and print an estimate. Times are as
measured on a 4 GB laptop GPU, whose speed varied a lot from run to run.
`make_app_screenshots.py` needs `pip install playwright` and then
`python -m playwright install chromium`.

<details>
<summary><b>Step 1 — download the datasets</b></summary>

Downloads everything from Hugging Face. No Kaggle account needed.

| Folder | Source | Contents |
| --- | --- | --- |
| `data_cifake/train/` | CIFAKE mirror | 50,000 REAL + 50,000 FAKE, 32×32 |
| `data_cifake/test/` | CIFAKE mirror | 10,000 REAL + 10,000 FAKE |
| `data_genimage_test/` | Tiny-GenImage (streamed, not the full 8 GB) | 3,500 REAL + 3,500 FAKE (500 from each of 7 generators), resized to 32×32 |

**Measured:** 120,000 PNG files in about 2.5 minutes (~800–900 images/sec), 0.27 GB on
disk. Progress prints every 5,000 images. The random seed is fixed, so the same images are
chosen every run.

**How GenImage is collected.** Step 1 streams the **validation** split first; if a
generator is still short when that split ends, it carries on into the **train** split and
fills only the gaps. Using GenImage's train split as test data is sound here because we
never train on GenImage — both models are trained on CIFAKE only, so every GenImage image
is unseen either way. REAL is then trimmed to equal the FAKE total, giving exactly 50/50.

**Known gap — SD14 does not exist in Tiny-GenImage.** It is declared as label id 5 in the
dataset's own generator list, but **neither split contains a single SD14 row** — validation
(7,000 rows) and train (28,000 rows) were both read to the end, all 35,000 rows checked.
This is a limit of the dataset, not a bug: the generator names are read straight from the
dataset, so the label mapping cannot be wrong. CIFAKE's fakes *are* Stable Diffusion 1.4,
so an SD14 column would have been the in-distribution control; without it, Table D is
entirely unseen generators, and the in-distribution baseline is CIFAKE's own test accuracy.

If the download is slow or fails, run it again — a folder that is already complete gets
skipped.
</details>

<details>
<summary><b>Step 2 — extract CLIP features</b></summary>

Passes each image through CLIP (ViT-B/32), turning it into 512 numbers (an *embedding*).
CLIP is **frozen**: it is never trained.

Inside the model (see `CLIPEncoder` in `models.py`):
`32×32 image → resize to 224×224 → CLIP normalisation → CLIP vision transformer → 512 numbers`

**Speed:** this step computes no gradients, so it uses `FEATURE_BATCH_SIZE = 128` and
**fp16 autocast**, roughly twice as fast. Features are converted back to float32 before
saving. This is the only step allowed to use autocast; Steps 4–8 need exact fp32 gradients.

**Expected output:** `X_train shape: (100000, 512) float32 | X_test shape: (20000, 512)
float32`, about 5 minutes on a 4 GB GPU. The first run also downloads ~350 MB of CLIP
weights. The saved `.npz` is about 250 MB.

**If you get "out of memory" here:** lower `FEATURE_BATCH_SIZE` (128, then 64), **not**
`BATCH_SIZE`.
</details>

<details>
<summary><b>Step 3 + make_table_a.py — train the classifier (Table A)</b></summary>

Trains **logistic regression** on the 512 numbers: `score = w · x + b`. Above 0 means REAL,
below 0 means FAKE. This is the linear probe from UnivFD (Ojha et al., CVPR 2023).

Step 3 saves `results/clip_logreg_head.npz` (512 weights + bias) and prints accuracy and a
confusion matrix. `make_table_a.py` then writes the table itself, including the per-class
FAKE/REAL breakdown for both models.

Fitting on 100,000 images takes a few minutes and may print a convergence warning; that is
normal at this scale.

**Precision note.** CLIP features are extracted under fp16 autocast. A full fp32 pass
changes **12 of 20,000** predictions — images close enough to the boundary that rounding
flips them — but accuracy is unchanged at 94.95%. `make_table_a.py` asserts the two paths
agree within rounding.
</details>

<details>
<summary><b>Step 4 + check_cnn_pgd.py — attack both models (Table B)</b></summary>

- **FGSM:** one large step in the direction that most increases the model's error.
- **PGD:** 10 small FGSM-like steps, each followed by projection back inside the epsilon
  ball. Much stronger than FGSM.
- **Epsilon** is 2/255, 4/255 and 8/255 — at most 2, 4 or 8 grey levels of change per
  pixel, invisible to the eye.
- **Transfer test:** images attacked on the CNN are shown to CLIP.

**Which images get attacked.** Not all 20,000: PGD runs 10 full CLIP forward+backward
passes per image. Step 4 uses a **fixed stratified subset** of `ATTACK_SUBSET_SIZE = 2000`
images — exactly 1,000 FAKE and 1,000 REAL, picked with `SEED` and saved to
`results/attack_subset_idx.npy` so the experiment can be audited.

**Why the models take pixels in [0, 1]:** the attack changes pixels, so both models must
start from the same kind of input; each normalises internally. The minor project's epsilon
was on the [−1, 1] scale, so its 0.05 is about 6/255 here.

**`check_cnn_pgd.py`** then re-attacks the CNN with 50 steps and 5 random restarts, to
check that Table B's CNN row is not an artefact of a weak attack. It lowers the numbers by
at most 3.15 points, and the restarts contribute only 0.30 of that — evidence that 10-step
PGD had substantially converged.

**Slow part:** PGD on CLIP, tens of minutes. On "out of memory", lower `BATCH_SIZE` to 8.
</details>

<details>
<summary><b>Step 5 + check_detector_fpr.py — learned attack detector (Table C)</b></summary>

For each image it computes 4 numbers, using **only that image** — no clean copy needed:

| Feature | Idea |
| --- | --- |
| `hf_ratio` | Attack noise is fine-grained, so it should add high-frequency energy (FFT). |
| `confidence` | Attacked images often get unusually high or low confidence. |
| `entropy` | How unsure the model is. |
| `jpeg_change` | Re-save as JPEG. Attack noise is fragile, so an attacked image's prediction shifts more. |

A logistic regression learns **clean vs attacked**, trained on clean + **FGSM only** and
tested on **PGD**, which it has never seen. The 2,000 attacked images are split in half:
1,000 to train the detector, 1,000 to test it.

**Learned weights:** `jpeg_change` +12.496, `confidence` +1.384, `entropy` +0.875,
`hf_ratio` −0.199. The FFT feature contributes very little and pulls the opposite way to
the other three — a likely explanation is that 32×32 images are already dominated by
high-frequency content, so there is little attack-specific signal left in that band.

**`check_detector_fpr.py`** re-measures the false-alarm rate on all 20,000 clean test
images rather than the 1,000-image held-out split, and splits it by class.
</details>

<details>
<summary><b>Step 6 — test on unseen generators (Table D)</b></summary>

Shows both models (trained only on CIFAKE's SD 1.4 fakes) images from 7 generators they
never saw — ADM, BigGAN, GLIDE, Midjourney, SD 1.5, VQDM and Wukong — 500 from each, plus
3,500 real photographs, 7,000 images in total. The `Count` column should read 500 for each.
</details>

<details>
<summary><b>Step 7 — does a JPEG re-save defend the model? (Table E)</b></summary>

Re-saves every image as JPEG quality 75 *before* classifying it. Step 5 used JPEG fragility
to *spot* an attack; this asks whether it can *undo* one.

**Expected output:** clean accuracy barely moves (94.95% → 94.70%, a 0.25-point cost),
while PGD images jump from 0.05% or below to 94.45 / 92.95 / 85.50%. The strongest attack is
the easiest to undo; FGSM at 8/255 is the hardest case at 64.15%.
</details>

<details>
<summary><b>Step 8 — can an attacker beat the defence? (Table F)</b></summary>

BPDA (Athalye et al., 2018). JPEG is not differentiable, so the attacker runs the real JPEG
on the forward pass and pretends it was the identity on the backward pass — one line,
`x + (jpeg(x) - x).detach()` — then runs 50-step PGD through the whole pipeline.

**Slow: about 2 hours.** It saves after every 5 batches and skips epsilons already
finished, so if it is interrupted just run it again.

**Expected output:** the defence holds at 2/255 (94.10%) and breaks at 8/255 (45.35%). The
Step 5 detector still catches 91.8 / 90.4 / 69.4% of these adaptive attacks.
</details>

---

## Project structure

```
clip-adversarial-ai-image-detection/
    config.py                    <- all paths and settings (edit this first)
    models.py                    <- the CNN, the CLIP model, and helpers (used by every step)

    step1_download_datasets.py   <- CIFAKE (120,000) + GenImage (7,000)
    step2_extract_features.py    <- frozen CLIP ViT-B/32 embeddings
    step3_train_classifier.py    <- logistic regression on the embeddings
    step4_attacks.py             <- FGSM + PGD on the CNN and CLIP          -> Table B
    step5_attack_detector.py     <- learned attack detector                 -> Table C
    step6_genimage_test.py       <- test on 7 unseen generators             -> Table D
    step7_jpeg_defense.py        <- JPEG q75 as a defence                   -> Table E
    step8_adaptive_attack.py     <- BPDA attack against that defence        -> Table F

    make_table_a.py              <- Table A CSV (step 3 prints it but saves no table)
    make_table_d_auroc.py        <- Table D's threshold-free AUROC columns
    make_paired_tests.py         <- McNemar tests, class margin, CLIP's AUROC on CIFAKE
    check_cnn_pgd.py             <- is Table B's CNN PGD row too weak? (50 steps, 5 restarts)
    check_detector_fpr.py        <- detector v1 false alarms on all 20,000 clean test images
    check_duplicate_images.py    <- test images repeated in training, and their effect
    make_bootstrap_ci.py         <- 95% bootstrap CIs for Tables A and D

    improve_a_mlp_head.py        <- Stage 2: the MLP head (final classifier) -> Table G
    improve_b_vitb16.py          <- Stage 2: CLIP ViT-B/16 variants
    improve_c_finetune.py        <- Stage 2: CLIP with its last blocks fine-tuned
    improve_d_ensemble.py        <- Stage 2: CNN + CLIP ensemble
    make_table_g.py              <- Table G + McNemar, from saved predictions
    improve_f_attacks.py         <- FGSM, PGD and GenImage on every model  -> Tables H-J

    phase4_a_detector_v1.py      <- Stage 3: v1 on the final classifier    -> Table K
    phase4_b_more_attacks.py     <- BIM, MI-FGSM, APGD-CE, Square          -> Table L
    phase4_features_v2.py        <- the eleven v2 features
    phase4_c_detector_v2.py      <- detector v2-LR (final)                 -> Table M
    phase4_c2_deployment_check.py<- false alarms on processed images      -> Table M2
    phase4_c3_detector_v3.py     <- detector v3 (option)                   -> Table M3
    phase4_c4_detector_v4.py     <- detector v4 (for the record)           -> Table M4
    phase4_d_adaptive.py         <- PGD then JPEG; detector-aware BPDA     -> Table N
    phase4_d2_orthogonal.py      <- 100-step orthogonal attack             -> Table N2
    make_table_n_counts.py       <- counts and 95% Wilson CIs for N and N2
    phase4_e_seeds.py            <- v2-LR over three seeds                 -> Table O
    phase5_e2_jpeg_defense.py    <- JPEG defence on the final classifier   -> Table E2
    phase5_f2_bpda.py            <- BPDA attack on that defence            -> Table F2

    make_figures.py              <- the nine 300-dpi figures, every value from a CSV
    make_app_screenshots.py      <- app screenshots for the report and slides
    make_demo_images.py          <- rebuilds demo_images/

    app.py                       <- Streamlit prototype demo
    .streamlit/config.toml       <- the app's light theme
    demo_images/                 <- 10 curated images for the demo
    requirements.txt             <- CPU-only packages for the Streamlit Cloud demo
    requirements-local.txt       <- packages for running everything locally (GPU)
    torchattacks/                <- unmodified torchattacks 3.5.1, see README_VENDORED.md

    results/
        ALL_RESULTS.md           <- the full write-up
        table_*.csv              <- every result table (A-F Stage 1; G-O, E2, F2 final)
        table_d_auroc.csv        <- Table D, measured threshold-free
        table_paired_tests.csv   <- the McNemar tests and the class margin
        bootstrap_ci.csv         <- 95% confidence intervals
        detector_fpr_full_test.csv
        duplicate_test_images.csv
        figures/                 <- the nine 300-dpi figures
        clip_logreg_head.npz     <- the Stage 1 linear probe
        attack_detector.joblib   <- the Stage 1 detector v1
        phase3/mlp_head.pt       <- the final classifier's MLP head
        phase4/detector_*.joblib <- the detectors, incl. v2-LR (final) and v3
        attack_subset_idx.npy    <- which 2,000 images were attacked

    paper/                       <- IEEE conference paper (LaTeX, about 8 pages, not yet re-measured)
    report/                      <- college project report (LaTeX)
    paper-for-overleaf.zip       <- the paper, ready to upload to Overleaf
    report-for-overleaf.zip      <- the report, ready to upload to Overleaf
    presentation/                <- the viva slides (15 slides, 16:9)
```

The datasets and three large artifacts are **not** committed (see `.gitignore`); rebuild
them with the commands above:

| Not in the repo | Size | Rebuild with |
| --- | --- | --- |
| `data_cifake/`, `data_genimage_test/` | 0.28 GB | `step1_download_datasets.py` |
| `results/clip_features.npz` | 247 MB | `step2_extract_features.py` |
| `results/clip_adv_images.pt` | 172 MB | `step4_attacks.py` |
| `results/clip_adv_bpda.pt` | 74 MB | `step8_adaptive_attack.py` |
| `results/phase4/mlp_adv_images.pt` | 172 MB | `phase4_a_detector_v1.py` |
| `results/phase4/mlp_adv_bpda.pt` | 37 MB | `phase5_f2_bpda.py` |
| `results/phase3/finetuned_clip.pt`, `clip_features_b16.npz` | ~600 MB | `improve_c_finetune.py`, `improve_b_vitb16.py` |

---

## Prototype

Running online at **https://clip-adversarial-ai-image-detection-ma8kvq42e8por93n6bwrwg.streamlit.app/**, or locally with:

```bash
streamlit run app.py
```

![The prototype's Analyze tab](results/ui_screenshots/desktop_1_analyze.png)

A Streamlit demo of the final system. It imports the project's own models, attacks and
detector features, and reads every headline number from the result CSVs, so it cannot
drift from the experiments.

- **Choose an image** — one of the ten curated images in `demo_images/` or an upload of
  your own; anything that is not 32×32 is shrunk and labelled as such.
- **Analyze tab** — the verdicts of the final classifier, the CNN and the attack detector.
  Choose the detector (v2-LR or v3) and its threshold (matched or 0.5); a toggle applies
  the JPEG defence. A scope note, *Where this detector can be trusted*, gives the 32×32
  limit, the adaptive-attack rates and the threshold trade-off.
- **Attack demo tab** — any of six attacks at 2, 4 or 8/255; before and after, whether the
  verdict flipped, whether the detector caught it (only reported when it flipped), and
  whether the JPEG defence repaired it.
- **Results tab** — five headline numbers, the nine figures, and every result table.

**Caveat for live demos.** The detector is built for native 32×32 images: an ordinary
photograph, shrunk to 32×32, will usually be flagged even when clean.

---

## Limitations

1. **Native 32×32 images only.** At the matched threshold the detector flags 30–41% of
   resized clean CIFAKE images (35.01% for 32→24→32, against 2.02% at 0.5) and up to 100%
   of downscaled photographs. Two retrained variants (v3, v4) did not remove this.
2. **It can be evaded.** A 100-step orthogonal attack gets 5.13% of images past the
   classifier and detector at the matched threshold and 29.49% at 0.5, measured on 78
   images (95% CIs 2.01–12.46% and 20.52–40.38%). Longer or joint attacks were not run.
3. **Perfect numbers are conditional.** 100.00% detection and AUROC 1.000 hold only for
   pristine CIFAKE images and attackers who ignore the detector.
4. **32×32 resolution, one backbone family.** GenImage images were shrunk from 256×256 or
   larger, so those numbers are a lower bound; its real images are ImageNet, not CIFAR-10,
   and SD 1.4 is absent, so there is no in-distribution control.
5. **What the seeds vary.** Three seeds redraw the detector's data split; each classifier
   comes from one training run, with bootstrap intervals over the test images only.
6. **The detector is fitted on images from the test split** — half of the 2,000-image
   attack subset — and tested on the disjoint other half; its false alarms are measured on
   the 19,000 test images it did not fit.
7. **378 test images also occur in the training set** (1.89%), a property of CIFAKE's own
   split. Removing them moved the CNN by −0.07 points and the Stage 1 probe by −0.02.
8. **An earlier version used the wrong activation function.** The encoder was configured
   as `ViT-B-32` (plain GELU) while its OpenAI weights were trained with QuickGELU. Every
   result was regenerated with `ViT-B-32-quickgelu`; the superseded numbers are
   archived in `results/v1_gelu/`.

Future work and the full discussion are in
[`results/ALL_RESULTS.md`](results/ALL_RESULTS.md).

---

## How to cite

If you use this code or these results, please cite the project:

```bibtex
@misc{shafi2026clipdetect,
  title  = {Detection of Adversarial Attacks in AI-Generated Images
            Using a CLIP-Based Model},
  author = {Shafi, Marwan and {Ajith Kumar}, Anamika and Bhati, Bhoopesh Singh},
  year   = {2026},
  note   = {B.Tech Major Project, Indian Institute of Information Technology Sonepat},
  url    = {https://github.com/marwaaann/clip-adversarial-ai-image-detection}
}
```

If the accompanying paper is published, please cite the paper instead.

## License

The code is released under the [MIT License](LICENSE). The datasets (CIFAKE, GenImage,
Food-101) and the OpenAI CLIP weights keep their own licences and are not redistributed
here.

### Key references

- Ojha, Li and Lee. *Towards Universal Fake Image Detectors that Generalize Across
  Generative Models.* CVPR 2023. (the linear-probe method)
- Madry et al. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR 2018.
  (PGD)
- Goodfellow, Shlens and Szegedy. *Explaining and Harnessing Adversarial Examples.* ICLR
  2015. (FGSM)
- Athalye, Carlini and Wagner. *Obfuscated Gradients Give a False Sense of Security.* ICML
  2018. (BPDA)
- Carlini and Wagner. *Adversarial Examples Are Not Easily Detected.* AISec 2017.
- De Rosa et al., 2024. (CLIP-based detectors under attack)
- Bryniarski, Hingun, Pachuca, Wang and Carlini. *Evading Adversarial Example Detection
  Defenses with Orthogonal Projected Gradient Descent.* ICLR 2022. (the orthogonal attack)
- Andriushchenko, Croce, Flammarion and Hein. *Square Attack.* ECCV 2020. (the black-box attack)

---

## Authors

**Marwan Shafi** — Indian Institute of Information Technology Sonepat, Computer Science and
Engineering.

**Anamika Ajith Kumar** — Indian Institute of Information Technology Sonepat, Computer
Science and Engineering.

Supervisor: **Dr. Bhoopesh Singh Bhati**.
