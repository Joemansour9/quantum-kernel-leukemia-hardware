"""
Step 14 - Does the hardware-minus-exact kernel deviation depend on the job / calibration regime?

For every hardware job (both job-mapping files) take the kernel entries it produced (row ranges in the
completed-pairs files), compare each with the exact noiseless value (ZZ: K_train/K_test_ideal_scale005; Z: exact
product-state kernel regenerated here), and report per job and per calibration regime:
  mean signed deviation (hardware - exact), mean absolute deviation, and the shot-noise-only expected mean |dev|
  (pair-specific binomial SD sqrt(p(1-p)/1024) * sqrt(2/pi) with p = exact value).
Calibration timestamps come from hardware/calibration/calibration_in_effect_per_job.json
(calibration_regimes_audit.py).
"""
import csv
import json
import os
import numpy as np
from collections import defaultdict
from qiskit.circuit.library import ZFeatureMap
from qiskit.quantum_info import Statevector

D = os.path.dirname(os.path.abspath(__file__))
HW = os.path.join(os.path.dirname(D), "hardware")
SHOTS = 1024
SCALE = float(open(f"{D}/chosen_angle_scale.txt").read().strip())
Xtr = np.load(f"{D}/X_train.npy") * SCALE

Kzz_tr = np.load(f"{D}/K_train_ideal_scale005.npy")
Kzz_te = np.load(f"{D}/K_test_ideal_scale005.npy")          # shape (n_test, n_train)
fz = ZFeatureMap(feature_dimension=4, reps=1)
params = list(fz.parameters)
S = np.array([Statevector(fz.assign_parameters(dict(zip(params, x)))).data for x in Xtr])
Kz_tr = np.abs(S.conj() @ S.T) ** 2


def rows(fname):
    return [(r[0], int(r[1]), int(r[2]), float(r[3])) for r in csv.reader(open(f"{HW}/{fname}")) if r]


def exact(kind, t, i, j):
    if kind == "ZZ":
        return Kzz_tr[i, j] if t == "train_train" else Kzz_te[j, i]
    return Kz_tr[i, j]


cal = {r["job_id"]: r for r in json.load(open(f"{HW}/calibration/calibration_in_effect_per_job.json"))}
out = []
for kind, rfile, mfile in [("ZZ", "completed_pairs.txt", "job_pair_mapping.json"),
                           ("Z", "completed_pairs_zfeaturemap_ablation.txt", "job_mapping_zfeaturemap_ablation.json")]:
    R = rows(rfile)
    for jb in json.load(open(f"{HW}/{mfile}"))["jobs"]:
        a, b = jb["completed_pairs_rows"]
        sub = R[a:b]
        ex = np.array([exact(kind, t, i, j) for t, i, j, v in sub])
        hw = np.array([v for t, i, j, v in sub])
        d = hw - ex
        shot = float((np.sqrt(ex * (1 - ex) / SHOTS) * np.sqrt(2 / np.pi)).mean())
        out.append({"kind": kind, "job": jb["job_id"], "n": b - a, "cal": cal[jb["job_id"]]["calibration_last_update"],
                    "q1_ro": cal[jb["job_id"]]["qubits"]["1"]["readout_error"],
                    "bias": float(d.mean()), "mad": float(np.abs(d).mean()), "shot": shot})

print("=== Per job: deviation of hardware kernel entries from the exact kernel ===")
print(f"{'kernel':6s} {'job':22s} {'n':>4s} {'calibration in effect':26s} {'q1 readout':>10s} {'mean(hw-exact)':>15s} {'mean|dev|':>10s} {'shot-only':>10s}")
for r in out:
    print(f"{r['kind']:6s} {r['job']:22s} {r['n']:4d} {r['cal']:26s} {r['q1_ro']:10.4f} {r['bias']:+15.4f} {r['mad']:10.4f} {r['shot']:10.4f}")

print("\n=== Per calibration regime (circuit-weighted) ===")
g = defaultdict(list)
for r in out:
    g[(r["kind"], r["cal"])].append(r)
for (k, c), rs in g.items():
    n = sum(r["n"] for r in rs)
    w = lambda f: sum(r[f] * r["n"] for r in rs) / n
    print(f"{k:3s} {c}: jobs={len(rs)} circuits={n} q1 readout error={rs[0]['q1_ro']:.4f} "
          f"mean(hw-exact)={w('bias'):+.4f} mean|dev|={w('mad'):.4f} shot-only={w('shot'):.4f}")
