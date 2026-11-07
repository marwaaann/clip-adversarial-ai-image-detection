"""
STEP 3 -- Train the real-vs-fake classifier on the CLIP embeddings.

Classifier = Logistic Regression (the simplest classifier there is):
    score z = w . x + b      (x = 512 CLIP numbers, w = 512 learned weights)
    z > 0  -> REAL,   z < 0 -> FAKE
This is exactly the "linear probe" idea from Ojha et al. (UnivFD, CVPR 2023).

We also scale every feature to mean 0 / std 1 first (StandardScaler) so
logistic regression trains well. At the end we fold the scaler into w and b,
so the whole thing is again just  z = w . x + b  on raw CLIP features.

Output: results/clip_logreg_head.npz  (used by Step 4 and 5)

Run:  python step3_train_classifier.py
"""
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

import config

data = np.load(Path(config.RESULTS_DIR) / "clip_features.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_test, y_test = data["X_test"], data["y_test"]

# 1) scale features
scaler = StandardScaler().fit(X_train)
Xtr = scaler.transform(X_train)
Xte = scaler.transform(X_test)

# 2) train logistic regression
clf = LogisticRegression(max_iter=5000)
clf.fit(Xtr, y_train)

# 3) evaluate
train_acc = accuracy_score(y_train, clf.predict(Xtr)) * 100
test_acc = accuracy_score(y_test, clf.predict(Xte)) * 100
cm = confusion_matrix(y_test, clf.predict(Xte))   # rows = true, cols = predicted; order FAKE, REAL

print(f"Train accuracy: {train_acc:.2f}%")
print(f"Test  accuracy: {test_acc:.2f}%   (minor CNN on full CIFAKE: 94.53%)")
print("Confusion matrix (rows = true FAKE/REAL, cols = predicted FAKE/REAL):")
print(cm)

# 4) fold the scaler into one weight vector w and bias b
#    scaled x = (x - mean) / scale   ->   z = coef . (x - mean)/scale + intercept
w = clf.coef_[0] / scaler.scale_
b = clf.intercept_[0] - np.sum(clf.coef_[0] * scaler.mean_ / scaler.scale_)

# sanity check: folded version must give the same predictions
z = X_test @ w + b
match = np.mean((z > 0).astype(int) == clf.predict(Xte)) * 100
print(f"Folded classifier agrees with sklearn on {match:.1f}% of test images (should be ~100%)")

out = Path(config.RESULTS_DIR) / "clip_logreg_head.npz"
np.savez(out, w=w, b=b)
print("Saved classifier ->", out)
