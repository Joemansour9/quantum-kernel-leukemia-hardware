"""
Step 11 - Entanglement ablation on the exact (noiseless) simulator:
ZZFeatureMap (reps=1, linear entanglement) vs ZFeatureMap (reps=1, product
state, no entangling gates) at angle scales 0.05 and 0.10, n=54 training set,
5-fold StratifiedKFold CV, 5 fold-assignment seeds.

The full 54x54 kernel is computed once per (scale, feature map); each fold's
train/validation submatrices are sliced from it (a pairwise fidelity does not
depend on which fold a sample lands in, so this is exact, not approximate).
Also reports off-diagonal correlation of each quantum kernel with a classical
cosine-similarity kernel on the same scaled features.

Real-hardware counterpart (scale 0.05 only): 09_ablation_real_hardware.py.
"""
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics.pairwise import cosine_similarity
from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

D = os.path.dirname(os.path.abspath(__file__))
X_train = np.load(f"{D}/X_train.npy")
y = np.load(f"{D}/y_train.npy")
nq = X_train.shape[1]
SEEDS = [42, 0, 1, 7, 123]


def cv_acc(K, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    s = []
    for tr, va in skf.split(K, y):
        clf = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr])
        s.append(accuracy_score(y[va], clf.predict(K[np.ix_(va, tr)])))
    return float(np.mean(s))


def offcorr(a, b):
    m = ~np.eye(a.shape[0], dtype=bool)
    return float(np.corrcoef(a[m], b[m])[0, 1])


summary = {}
for scale in [0.05, 0.10]:
    Xs = X_train * scale
    Kzz = FidelityQuantumKernel(feature_map=ZZFeatureMap(nq, reps=1, entanglement="linear")).evaluate(x_vec=Xs)
    Kz = FidelityQuantumKernel(feature_map=ZFeatureMap(nq, reps=1)).evaluate(x_vec=Xs)
    Kc = cosine_similarity(Xs)
    print(f"=== scale={scale} ===")
    m = ~np.eye(len(y), dtype=bool)
    print(f"  off-diag mean/std: ZZ {Kzz[m].mean():.4f}/{Kzz[m].std():.4f}   Z {Kz[m].mean():.4f}/{Kz[m].std():.4f}")
    print(f"  off-diag correlation: ZZ-vs-Z {offcorr(Kzz, Kz):.4f}  ZZ-vs-cosine {offcorr(Kzz, Kc):.4f}  "
          f"Z-vs-cosine {offcorr(Kz, Kc):.4f}")
    rows = []
    for s in SEEDS:
        a, b = cv_acc(Kzz, s), cv_acc(Kz, s)
        rows.append((s, a, b, a - b))
        print(f"  seed={s:4d}  ZZ={a:.4f}  Z={b:.4f}  diff(ZZ-Z)={a - b:+.4f}")
    diffs = np.array([r[3] for r in rows])
    summary[scale] = diffs
    print(f"  -> entangled better in {(diffs > 1e-9).sum()}/5 seeds, worse in {(diffs < -1e-9).sum()}/5, "
          f"tie {(abs(diffs) <= 1e-9).sum()}/5; mean diff {diffs.mean():+.4f} "
          f"(range {diffs.min():+.4f} to {diffs.max():+.4f}); one validation sample ~ {100 / len(y) * 1:.1f}pp\n")
