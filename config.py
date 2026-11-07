"""
config.py -- ALL settings for the project live here.
Every path here is relative to the repository root, so run scripts from that folder.
"""

# ---- 1. Your trained CNN from the minor project ----
# The minor project's trained CNN (about 2.4 MB), included in the repository at
# weights/cnn_model.pth. Used by Steps 4-8, the Stage 2 ensemble and the app's CNN verdict.
CNN_WEIGHTS = "weights/cnn_model.pth"

# ---- 2. Datasets downloaded by Step 1 ----
CIFAKE_DIR = "data_cifake"           # FULL CIFAKE: train/ and test/, each with REAL/ and FAKE/
TRAIN_PER_CLASS = 50000              # 50,000 REAL + 50,000 FAKE = the whole CIFAKE train split
TEST_PER_CLASS = 10000               # 10,000 REAL + 10,000 FAKE = the whole CIFAKE test split

GENIMAGE_DIR = "data_genimage_test"  # Tiny-GenImage test set: REAL/ and FAKE/
GENIMAGE_PER_GENERATOR = 500         # 500 fakes per generator. The validation split holds 500 of
                                     # each, so this is its maximum. REAL is matched to the FAKE
                                     # total, so the GenImage test set is exactly 50/50.

# ---- 3. Where each step saves its output ----
RESULTS_DIR = "results"

# ---- 4. CLIP model ----
# "-quickgelu" matters. The OpenAI CLIP weights were trained with QuickGELU, so the
# plain "ViT-B-32" string builds the tower with the wrong activation (nn.GELU) and
# open_clip prints a mismatch warning. See the Methods note in results/ALL_RESULTS.md.
CLIP_ARCH = "ViT-B-32-quickgelu"
CLIP_PRETRAINED = "openai"

# ---- 5. Attack settings (pixel scale 0-1, so 8/255 = 8 grey levels out of 255) ----
EPSILONS = [2 / 255, 4 / 255, 8 / 255]
PGD_STEPS = 10

# Attacking all 20,000 test images would take many hours (PGD on CLIP is the slow
# part). Step 4 instead attacks a fixed, balanced sample of the test set:
ATTACK_SUBSET_SIZE = 2000            # 1,000 FAKE + 1,000 REAL, chosen with SEED

# ---- 6. Misc ----
BATCH_SIZE = 16            # used wherever gradients are needed (Steps 4-6). 4 GB GPU (RTX 3050
                           # Laptop); lower to 8 if you get "CUDA out of memory"
FEATURE_BATCH_SIZE = 128   # Step 2 only: no gradients there, so a much bigger batch fits
SEED = 42                  # same seed = same random choices every run
