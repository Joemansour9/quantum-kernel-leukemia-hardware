"""
Step 12 - Classical baselines on the SAME 54/18 split (seed 42) used for the
quantum-kernel results, on three feature sets:
  (i)   the 4 angle-scaled PCA components the quantum model sees (saved X_train/X_test);
  (ii)  the top-40 Welch-t genes, standardized (train-fit only);
  (iii) all 7,129 genes, standardized (train-fit only).
Models: RBF SVM with sklearn defaults (C=1, gamma='scale'); RBF SVM, linear SVM,
logistic regression (L2) and k-NN with hyperparameters chosen by 5-fold
stratified CV (seed 42) on the TRAINING set only; random forest (500 trees,
seed 42, untuned). Test indices refer to the saved test ordering, so index 15
is the same patient reported in 10_three_way_comparison_output.txt.

The CV accuracy reported for tuned models is the grid-search CV score; like the
angle-scale CV in 03c, it is selection-biased (best of several candidates), so
compare it to the quantum CV accuracy only descriptively.
"""
import os
import warnings
import numpy as np
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import pipeline_utils as U

warnings.filterwarnings("ignore")
D = U.D
X, y_bin = U.load_expression()
idx_tr, idx_te = U.split_indices(y_bin, 42)
F = U.build_features(X, y_bin, idx_tr, idx_te)
ytr, yte = y_bin[idx_tr], y_bin[idx_te]

# consistency checks against the saved pipeline outputs
assert np.allclose(F["angles_train"], np.load(f"{D}/X_train.npy"), atol=1e-9)
assert np.allclose(F["angles_test"], np.load(f"{D}/X_test.npy"), atol=1e-9)
assert (ytr == np.load(f"{D}/y_train.npy")).all() and (yte == np.load(f"{D}/y_test.npy")).all()
saved_genes = open(f"{D}/top_genes.txt").read().split()
assert [str(g) for g in F["top_genes"]] == saved_genes, "top-40 genes differ from saved top_genes.txt"
print(f"split check OK: train {len(ytr)} ({np.bincount(ytr).tolist()} ALL/AML), test {len(yte)} ({np.bincount(yte).tolist()})")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "RBF SVM (defaults)": (SVC(kernel="rbf"), None),
    "RBF SVM (tuned C,gamma)": (SVC(kernel="rbf"), {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.001, 0.01, 0.1, 1]}),
    "Linear SVM (tuned C)": (LinearSVC(max_iter=20000), {"C": [1e-5, 1e-4, 1e-3, 0.01, 0.1, 1, 10, 100]}),
    "Logistic regression (tuned C)": (LogisticRegression(max_iter=5000), {"C": [1e-5, 1e-4, 1e-3, 0.01, 0.1, 1, 10, 100]}),
    "k-NN (tuned k)": (KNeighborsClassifier(), {"n_neighbors": [1, 3, 5, 7, 9]}),
    "Random forest (500 trees)": (RandomForestClassifier(n_estimators=500, random_state=42), None),
}
sets = {
    "4 PCA components (angle-scaled; the quantum model's input)": (F["angles_train"], F["angles_test"]),
    "top-40 genes (standardized)": (F["top40_train"], F["top40_test"]),
    "all 7,129 genes (standardized)": (F["all_train"], F["all_test"]),
}
for sname, (Xa, Xb) in sets.items():
    print(f"\n=== Feature set: {sname} ===")
    for mname, (est, grid) in models.items():
        if grid:
            gs = GridSearchCV(est, grid, cv=cv, scoring="accuracy").fit(Xa, ytr)
            model, cvacc, note = gs.best_estimator_, gs.best_score_, f"best={gs.best_params_}"
        else:
            model = est.fit(Xa, ytr)
            from sklearn.model_selection import cross_val_score
            cvacc, note = cross_val_score(est, Xa, ytr, cv=cv).mean(), "no tuning"
        p = model.predict(Xb)
        acc, f1 = accuracy_score(yte, p), f1_score(yte, p, zero_division=0)
        lo, hi = U.wilson(int((p == yte).sum()), len(yte))
        tn, fp, fn, tp = confusion_matrix(yte, p, labels=[0, 1]).ravel()
        print(f"{mname:30s} test acc={acc:.3f} (Wilson {lo:.3f}-{hi:.3f}) F1={f1:.3f} "
              f"[TN={tn} FP={fp} FN={fn} TP={tp}] misclassified={np.where(p != yte)[0].tolist()} "
              f"| train CV acc={cvacc:.3f} ({note})")
