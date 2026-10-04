"""
Step 13 - Repeated stratified-split robustness (exact simulation + classical models).

For each split seed (75/25 stratified; seed 42 is the split used everywhere else) the
ENTIRE pipeline is refit on that split's training partition only (Welch top-40 genes,
StandardScaler, PCA-4, angle range -- see pipeline_utils.build_features), then:
  quantum (exact statevector kernel, ZZFeatureMap reps=1 linear, SVC precomputed C=1):
    * "nested scale": angle scale chosen per split by 5-fold stratified CV (seed 42) on
      that split's training set over the same 8-value grid as 03c (ties -> smaller
      scale, as in 03c) -- no information from the test partition or other splits;
    * "fixed 0.05": the scale chosen on the seed-42 training set. Descriptive only:
      0.05 was selected using seed-42 training patients, who appear in other splits'
      test sets, so this variant is mildly optimistic for seeds != 42.
  classical (hyperparameters tuned by 5-fold CV on the training set only unless noted):
    RBF SVM defaults on the 4 angle features; RBF SVM tuned on the 4 features;
    logistic regression tuned on top-40 genes; random forest (500 trees, untuned) on
    top-40 genes.
Exact statevector kernel = |<psi(x)|psi(y)>|^2, identical to the FidelityQuantumKernel
used elsewhere (asserted against K_train_ideal_scale005.npy for seed 42).

Splits overlap heavily (each draws 18 test patients from the same 72), so the spread
across seeds is descriptive of split sensitivity, not an inferential sampling distribution.
Hardware results exist only for seed 42 (QPU cost); this script does not use hardware.
"""
import sys
import warnings
import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
import pipeline_utils as U

warnings.filterwarnings("ignore")
N_SPLITS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SCALES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
FIXED_SCALE = float(open(f"{U.D}/chosen_angle_scale.txt").read().strip())
fmap = ZZFeatureMap(feature_dimension=4, reps=1, entanglement="linear")
params = list(fmap.parameters)


def states(A):
    return np.array([Statevector(fmap.assign_parameters(dict(zip(params, x)))).data for x in A])


def kern(SA, SB):
    return np.abs(SA.conj() @ SB.T) ** 2


def cv_from_kernel(K, y, seed=42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    s = []
    for tr, va in skf.split(K, y):
        p = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr]).predict(K[np.ix_(va, tr)])
        s.append(accuracy_score(y[va], p))
    return float(np.mean(s))


X, y_bin = U.load_expression()
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for seed in range(N_SPLITS):
    itr, ite = U.split_indices(y_bin, seed)
    F = U.build_features(X, y_bin, itr, ite)
    ytr, yte = y_bin[itr], y_bin[ite]
    A_tr, A_te = F["angles_train"], F["angles_test"]
    if seed == 42:
        assert np.allclose(A_tr, np.load(f"{U.D}/X_train.npy"), atol=1e-9)

    # quantum: per-scale train kernel (CV for scale choice) and test kernels
    cvs, Ks = [], {}
    for s in SCALES:
        S_tr, S_te = states(A_tr * s), states(A_te * s)
        Ktr, Kte = kern(S_tr, S_tr), kern(S_te, S_tr)
        if seed == 42 and s == 0.05:
            assert np.allclose(Ktr, np.load(f"{U.D}/K_train_ideal_scale005.npy"), atol=1e-9)
            assert np.allclose(Kte, np.load(f"{U.D}/K_test_ideal_scale005.npy"), atol=1e-9)
        cvs.append(cv_from_kernel(Ktr, ytr))
        Ks[s] = (Ktr, Kte)
    best = SCALES[int(np.argmax(cvs))]            # argmax returns first max -> smaller scale on ties
    res = {"seed": seed, "nested_scale": best, "nested_cv": max(cvs)}

    def q_eval(s):
        Ktr, Kte = Ks[s]
        p = SVC(kernel="precomputed").fit(Ktr, ytr).predict(Kte)
        return accuracy_score(yte, p), f1_score(yte, p, zero_division=0)

    res["q_nested_acc"], res["q_nested_f1"] = q_eval(best)
    res["q_fixed_acc"], res["q_fixed_f1"] = q_eval(FIXED_SCALE)

    def c_eval(est, grid, Xa, Xb, key):
        m = GridSearchCV(est, grid, cv=cv5).fit(Xa, ytr).best_estimator_ if grid else est.fit(Xa, ytr)
        p = m.predict(Xb)
        res[key + "_acc"], res[key + "_f1"] = accuracy_score(yte, p), f1_score(yte, p, zero_division=0)

    c_eval(SVC(kernel="rbf"), None, A_tr, A_te, "rbf_default")
    c_eval(SVC(kernel="rbf"), {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.001, 0.01, 0.1, 1]}, A_tr, A_te, "rbf_tuned")
    c_eval(LogisticRegression(max_iter=5000), {"C": [1e-5, 1e-4, 1e-3, 0.01, 0.1, 1, 10, 100]},
           F["top40_train"], F["top40_test"], "logreg_top40")
    c_eval(RandomForestClassifier(n_estimators=500, random_state=42), None, F["top40_train"], F["top40_test"], "rf_top40")
    rows.append(res)
    if seed % 10 == 0 or seed == N_SPLITS - 1:
        print(f"[seed {seed:3d}] nested scale={best} q_nested_acc={res['q_nested_acc']:.3f} "
              f"q_fixed_acc={res['q_fixed_acc']:.3f} rbf_default={res['rbf_default_acc']:.3f}", flush=True)

import csv
with open(f"{U.D}/13_split_robustness_rows.csv", "w", newline="") as _f:
    _w = csv.DictWriter(_f, fieldnames=list(rows[0].keys()))
    _w.writeheader()
    _w.writerows(rows)

keys = [("q_nested", "Quantum kernel, nested scale choice"), ("q_fixed", "Quantum kernel, fixed scale 0.05 (see header)"),
        ("rbf_default", "RBF SVM defaults, 4 features"), ("rbf_tuned", "RBF SVM tuned, 4 features"),
        ("logreg_top40", "Logistic regression tuned, top-40 genes"), ("rf_top40", "Random forest, top-40 genes")]
print(f"\n=== Test accuracy / F1 across {N_SPLITS} stratified 54/18 splits (seeds 0..{N_SPLITS - 1}) ===")
print(f"{'model':48s} {'acc mean':>8s} {'sd':>6s} {'median':>7s} {'2.5%':>6s} {'97.5%':>6s} {'min':>6s} {'F1 mean':>8s}")
for k, name in keys:
    a = np.array([r[k + "_acc"] for r in rows]); f = np.array([r[k + "_f1"] for r in rows])
    print(f"{name:48s} {a.mean():8.3f} {a.std(ddof=1):6.3f} {np.median(a):7.3f} "
          f"{np.percentile(a, 2.5):6.3f} {np.percentile(a, 97.5):6.3f} {a.min():6.3f} {f.mean():8.3f}")
print("\n=== Paired difference in test accuracy per split (quantum minus classical) ===")
for qk in ["q_nested", "q_fixed"]:
    for ck, cname in keys[2:]:
        d = np.array([r[qk + "_acc"] - r[ck + "_acc"] for r in rows])
        print(f"{dict(keys)[qk][:36]:36s} - {cname[:40]:40s} mean {d.mean():+.4f}  "
              f"quantum better/equal/worse in {(d > 1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()} splits")
sc = np.array([r["nested_scale"] for r in rows])
print("\nNested scale choice counts:", {float(s): int((sc == s).sum()) for s in SCALES})
r42 = [r for r in rows if r["seed"] == 42]
if r42:
    r = r42[0]
    print(f"\nSeed 42 (the split used for hardware): nested scale={r['nested_scale']}, q_nested_acc={r['q_nested_acc']:.3f}, "
          f"q_fixed_acc={r['q_fixed_acc']:.3f}, rbf_default={r['rbf_default_acc']:.3f}")
    allq = np.array([x["q_fixed_acc"] for x in rows])
    print(f"Seed-42 fixed-scale accuracy percentile among all splits: {100 * (allq < r['q_fixed_acc']).mean():.0f}% strictly lower, "
          f"{100 * (allq == r['q_fixed_acc']).mean():.0f}% equal")
