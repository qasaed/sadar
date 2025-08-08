#!/usr/bin/env python
# coding: utf-8

# In[2]:


get_ipython().run_line_magic('pip', 'install -q matplotlib')


# In[3]:


import os, sys, json, math
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import joblib
import matplotlib.pyplot as plt

DATA_FILE = "hall_sensor_simulated.csv"
OUT_DIR = Path("./outputs")
OUT_DIR.mkdir(exist_ok=True, parents=True)

df = pd.read_csv(DATA_FILE)
REQUIRED = ["Bx_uT","By_uT","Bz_uT","Bmag_uT","I_adc","label"]
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    raise SystemExit(f"Missing columns: {missing}")

FEATURES = ["Bx_uT","By_uT","Bz_uT","Bmag_uT","I_adc"]
X = df[FEATURES].copy()
y = df["label"].astype(int)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_tr, y_tr)

y_hat = clf.predict(X_te)
acc = accuracy_score(y_te, y_hat)
report = classification_report(y_te, y_hat, digits=3)
cm = confusion_matrix(y_te, y_hat)

with open(OUT_DIR / "metrics.txt", "w", encoding="utf-8") as f:
    f.write(f"Accuracy: {acc:.3f}\n\n")
    f.write("Classification report:\n")
    f.write(report + "\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(cm) + "\n")

fig = plt.figure()
plt.imshow(cm, interpolation='nearest')
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['Normal(0)', 'Defect(1)'])
plt.yticks(tick_marks, ['Normal(0)', 'Defect(1)'])
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
plt.close(fig)

try:
    proba = clf.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, proba)
    auc_val = auc(fpr, tpr)
    fig = plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc_val:.3f}")
    plt.plot([0,1], [0,1], linestyle="--")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve"); plt.legend()
    fig.savefig(OUT_DIR / "roc.png", dpi=150)
    plt.close(fig)
except:
    pass

if hasattr(clf, "feature_importances_"):
    imps = clf.feature_importances_
    order = np.argsort(imps)[::-1]
    fig = plt.figure()
    plt.bar(range(len(FEATURES)), imps[order])
    plt.xticks(range(len(FEATURES)), np.array(FEATURES)[order], rotation=30, ha='right')
    plt.title("Feature Importance"); plt.tight_layout()
    fig.savefig(OUT_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")

with open(OUT_DIR / "metrics.txt", "a", encoding="utf-8") as f:
    f.write("\nCross-Validation (5-fold) Accuracies:\n")
    f.write(", ".join([f"{s:.3f}" for s in cv_scores]) + "\n")
    f.write(f"Mean ± Std: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}\n")

joblib.dump({"model": clf, "columns": FEATURES}, OUT_DIR / "hall_sensor_model.joblib")


# In[4]:


import joblib
import pandas as pd

model_data = joblib.load("outputs/hall_sensor_model.joblib")
model = model_data["model"]
features = model_data["columns"]

df = pd.read_csv("hall_sensor_simulated.csv")

X = df[features]

predictions = model.predict(X)

print("أول 10 توقعات:", predictions[:10])

