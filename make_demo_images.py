"""
Build demo_images/ -- 5 FAKE + 5 REAL images for the prototype app.

A live demo should not open on an image the models get wrong, so these are picked to be
unambiguous for the FINAL system: the frozen CLIP ViT-B/32 (QuickGELU) + MLP head
classifier and the Phase 4 attack detectors. An image qualifies only if:
  - the classifier gets it right, with confidence above 95%
  - the CNN also gets it right, ALSO with confidence above 95% (the app shows both, and
    a disagreement -- or a hesitant CNN -- confuses the story)
  - BOTH detectors, v2-LR and v3, call it clean at their matched thresholds, so switching
    detector in the app never turns a demo image "Suspicious"
  - the detector did NOT train on it (the 1,000 detector-training images are excluded)

Among the images that qualify, the most confident come first.

The detector features are the 11 v2 features Phase 4c already computed for all 20,000
test images (results/phase4/features_v2_clean20k.npz), read from that cache rather than
recomputed; they are byte-for-byte what phase4_features_v2.extract_features_v2 returns.

Output: demo_images/fake_1..5.png and real_1..5.png  (rebuilt from scratch each run)

Run:  python make_demo_images.py   (needs phase4_c_detector_v2.py and phase4_c3_detector_v3.py done)
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import phase4_common as p4
from check_detector_fpr import held_out_mask
from models import DEVICE, load_cnn, load_split, make_loader

MIN_CONFIDENCE = 0.95        # BOTH models must be at least this sure
PER_CLASS = 5
DETECTORS = ["v2-LR", "v3"]


def main():
    classifier, cnn = p4.load_mlp_classifier(), load_cnn()
    test_ds = load_split("test")
    n = len(test_ds)
    print(f"searching {n} test images | classes: {test_ds.class_to_idx}")

    clf_probs, cnn_probs, ys, done = [], [], [], 0
    for images, y in make_loader(test_ds):
        with torch.no_grad():
            x = images.to(DEVICE)
            clf_probs.append(F.softmax(classifier(x), 1).cpu().numpy())
            cnn_probs.append(F.softmax(cnn(x), 1).cpu().numpy())
        ys.append(y.numpy())
        done += len(y)
        if done % 4000 == 0:
            print(f"  {done}/{n} images")

    clf_p, cnn_p, y = np.concatenate(clf_probs), np.concatenate(cnn_probs), np.concatenate(ys)
    X = np.load(p4.PHASE4 / "features_v2_clean20k.npz")["X"]
    assert len(X) == n, "cached detector features do not match the test set"

    scores, thresholds = {}, {}
    for name in DETECTORS:
        pipe, cols = p4.load_detector(name)
        scores[name] = pipe.predict_proba(X[:, cols])[:, 1]
        thresholds[name] = p4.matched_threshold(name)
    clean_for_all = np.all([scores[d] <= thresholds[d] for d in DETECTORS], axis=0)
    not_trained_on, _ = held_out_mask(n)

    clf_correct = clf_p.argmax(1) == y
    cnn_correct = cnn_p.argmax(1) == y
    clf_conf = clf_p.max(1)
    cnn_conf = cnn_p.max(1)

    demo_dir = Path("demo_images")
    if demo_dir.exists():
        shutil.rmtree(demo_dir)                  # rebuilt from scratch, never merged
    demo_dir.mkdir()

    picked = []
    for class_id, class_name in enumerate(["FAKE", "REAL"]):
        ok = ((y == class_id) & clf_correct & cnn_correct & (clf_conf > MIN_CONFIDENCE)
              & (cnn_conf > MIN_CONFIDENCE)
              & clean_for_all & not_trained_on)
        cand = np.flatnonzero(ok)
        # most confident first; ties broken by the least suspicious to v2-LR
        cand = cand[np.lexsort((scores["v2-LR"][cand], -clf_conf[cand]))]
        print(f"{class_name}: {len(cand)} candidates (classifier & CNN correct, "
              f"both > {MIN_CONFIDENCE:.0%} sure, clean to v2-LR and v3, "
              f"not a detector-training image)")
        for k, i in enumerate(cand[:PER_CLASS], start=1):
            src = Path(test_ds.samples[i][0])
            dst = demo_dir / f"{class_name.lower()}_{k}.png"
            shutil.copy(src, dst)
            picked.append({"file": dst.name, "true": class_name, "source": src.name,
                           "classifier conf %": round(float(clf_conf[i] * 100), 4),
                           "CNN conf %": round(float(cnn_p[i].max() * 100), 2),
                           "v2-LR score %": round(float(scores["v2-LR"][i] * 100), 4),
                           "v3 score %": round(float(scores["v3"][i] * 100), 4)})

    print()
    print(pd.DataFrame(picked).to_string(index=False))
    print(f"\n{len(picked)} images written to {demo_dir.resolve()}")
    print("matched thresholds: " + ", ".join(f"{d} {thresholds[d] * 100:.2f}%"
                                             for d in DETECTORS))


if __name__ == "__main__":
    main()
