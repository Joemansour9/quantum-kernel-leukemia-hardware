"""
Step 9 - Real-hardware entanglement ablation: ZZFeatureMap (entangled; existing
K_train_hardware_full.npy) vs ZFeatureMap (product state; 08_ablation_*.py data),
both on ibm_marrakesh at angle_scale=0.05, n=54 train, 5-fold StratifiedKFold CV
over 5 seeds (same protocol as the simulated ablation). Also verifies the
ZFeatureMap data (completeness, mapping contiguity, live tag re-fetch) first.
"""
import csv
import json
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_ibm_runtime import QiskitRuntimeService

D = os.path.dirname(os.path.abspath(__file__))
HW = os.path.join(os.path.dirname(D), "hardware")
X = np.load(f"{D}/X_train.npy") * float(open(f"{D}/chosen_angle_scale.txt").read())
y = np.load(f"{D}/y_train.npy")
n = len(y)

# ---------- 1. verify the ZFeatureMap data ----------
rows = [r for r in csv.reader(open(f"{HW}/completed_pairs_zfeaturemap_ablation.txt")) if r]
keys = [(r[0], int(r[1]), int(r[2])) for r in rows]
vals = np.array([float(r[3]) for r in rows])
expected = {("train_train", i, j) for i in range(n) for j in range(i + 1, n)}
print("=== Verification ===")
print(f"rows={len(rows)} unique={len(set(keys))} expected={len(expected)} "
      f"exact_match={set(keys) == expected} NaN={int(np.isnan(vals).sum())} "
      f"range=[{vals.min():.5f},{vals.max():.5f}]")
assert set(keys) == expected and len(keys) == len(set(keys)) and not np.isnan(vals).any()

m = json.load(open(f"{HW}/job_mapping_zfeaturemap_ablation.json"))
jobs = m["jobs"]
cursor = 0
for jb in jobs:
    a, b = jb["completed_pairs_rows"]
    assert a == cursor, f"gap/overlap at {jb['job_id']}: starts {a}, expected {cursor}"
    assert b - a == jb["n_circuits"]
    cursor = b
assert cursor == len(rows)
print(f"mapping: {len(jobs)} jobs, contiguous [0,{cursor}), circuits sum={sum(j['n_circuits'] for j in jobs)}")

for jb in jobs:
    svc = QiskitRuntimeService(name=jb["account"])
    live = svc.job(jb["job_id"])
    ok = live.tags == [jb["tag"]] and str(live.status()) in ("DONE", "JobStatus.DONE")
    print(f"  {jb['job_id']} [{jb['account']}] status={live.status()} live_tags={live.tags} "
          f"n_circuits={jb['n_circuits']} OK={ok}")
    assert ok

# ---------- 2. assemble ----------
Kz = np.eye(n)
for (t, i, j), v in zip(keys, vals):
    Kz[i, j] = Kz[j, i] = v
np.save(f"{D}/K_train_hardware_zfeaturemap.npy", Kz)
Kzz = np.load(f"{D}/K_train_hardware_full.npy")

Kz_ideal = FidelityQuantumKernel(feature_map=ZFeatureMap(feature_dimension=4, reps=1)).evaluate(x_vec=X)
Kzz_ideal = np.load(f"{D}/K_train_ideal_scale005.npy")

off = ~np.eye(n, dtype=bool)
print("\n=== Kernel-level (off-diagonal) ===")
for name, K in [("ZZ ideal", Kzz_ideal), ("ZZ hardware", Kzz), ("Z ideal", Kz_ideal), ("Z hardware", Kz)]:
    print(f"{name:12s} mean={K[off].mean():.4f} std={K[off].std():.4f}")
print(f"ZZ hw vs ideal: mean|diff|={np.abs(Kzz - Kzz_ideal)[off].mean():.4f} max={np.abs(Kzz - Kzz_ideal)[off].max():.4f}")
print(f"Z  hw vs ideal: mean|diff|={np.abs(Kz - Kz_ideal)[off].mean():.4f} max={np.abs(Kz - Kz_ideal)[off].max():.4f}")
def _exp_shot(K_exact):
    p = K_exact[off]
    return float((np.sqrt(p * (1 - p) / 1024) * np.sqrt(2 / np.pi)).mean())


print(f"shot-noise-only expected mean|diff| vs exact kernel (1024 shots, pair-specific): "
      f"ZZ {_exp_shot(Kzz_ideal):.4f}   Z {_exp_shot(Kz_ideal):.4f}")


# ---------- 3. CV ablation ----------
def cv(K, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    s = []
    for tr, va in skf.split(K, y):
        clf = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr])
        s.append(accuracy_score(y[va], clf.predict(K[np.ix_(va, tr)])))
    return np.mean(s)


seeds = [42, 0, 1, 7, 123]
print("\n=== 5-fold CV accuracy, scale=0.05, n=54 ===")
print("seed   ZZ_hw   Z_hw    diff(hw)   | ZZ_ideal Z_ideal diff(ideal)")
res = []
for s in seeds:
    a, b, c, d = cv(Kzz, s), cv(Kz, s), cv(Kzz_ideal, s), cv(Kz_ideal, s)
    res.append((a, b, c, d))
    print(f"{s:4d}  {a:.4f}  {b:.4f}  {a - b:+.4f}     | {c:.4f}   {d:.4f}   {c - d:+.4f}")
r = np.array(res)
dh, di = r[:, 0] - r[:, 1], r[:, 2] - r[:, 3]
print(f"\nhardware: entangled better in {(dh > 1e-9).sum()}/5 seeds, worse in {(dh < -1e-9).sum()}/5, "
      f"mean diff={dh.mean():+.4f}")
print(f"ideal   : entangled better in {(di > 1e-9).sum()}/5 seeds, worse in {(di < -1e-9).sum()}/5, "
      f"mean diff={di.mean():+.4f}")
