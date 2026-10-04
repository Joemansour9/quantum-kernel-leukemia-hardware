"""
Step 16 - Does the product-state (ZFeatureMap) kernel catch up with the ZZ kernel if its angle scale is tuned too?

Steps 09/11 compare ZZ and Z kernels at the SAME angle scale s. Because the two maps have different effective
bandwidths, that does not isolate entanglement. Here both maps are swept over the same grid of scales used in 03c
(exact statevector kernels, 54 training samples), reporting the 5-fold stratified CV accuracy averaged over the same
five fold-assignment seeds as step 11, plus the off-diagonal spread of each kernel.
"""
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
from qiskit.quantum_info import Statevector

D = os.path.dirname(os.path.abspath(__file__))
X = np.load(f"{D}/X_train.npy")
y = np.load(f"{D}/y_train.npy")
SCALES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
SEEDS = [42, 0, 1, 7, 123]
maps = {"ZZ": ZZFeatureMap(4, reps=1, entanglement="linear"), "Z": ZFeatureMap(4, reps=1)}


def kernel(fm, Xs):
    ps = list(fm.parameters)
    S = np.array([Statevector(fm.assign_parameters(dict(zip(ps, x)))).data for x in Xs])
    return np.abs(S.conj() @ S.T) ** 2


def cv(K, seed):
    out = []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(K, y):
        p = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr]).predict(K[np.ix_(va, tr)])
        out.append(accuracy_score(y[va], p))
    return float(np.mean(out))


off = ~np.eye(len(y), dtype=bool)
res = {k: [] for k in maps}
print(f"{'scale':>6s} | {'ZZ off-diag mean/SD':>20s} {'ZZ CV (mean of 5 seeds)':>24s} | {'Z off-diag mean/SD':>20s} {'Z CV (mean of 5 seeds)':>24s}")
for s in SCALES:
    line = f"{s:6.2f} |"
    for k, fm in maps.items():
        K = kernel(fm, X * s)
        c = float(np.mean([cv(K, sd) for sd in SEEDS]))
        res[k].append(c)
        line += f" {K[off].mean():9.3f}/{K[off].std():.3f} {c:24.4f} |"
    print(line)
print()
for k in maps:
    b = int(np.argmax(res[k]))
    print(f"{k}: best mean CV accuracy {res[k][b]:.4f} at scale {SCALES[b]}; scales reaching >= 0.98: {[s for s, c in zip(SCALES, res[k]) if c >= 0.98]}")
