"""Independent verification of the pilot results (does not import 04_analyze_pilot.py or pilot_common.py).

1. Raw counts file against the counts stored by the service for the job (read-only re-fetch).
2. Every point estimate in pilot_results.json recomputed from the raw counts with different code
   (explicit loops, np.linalg.solve per pair, different array layout).
3. Bootstrap standard errors recomputed with a different generator and seed; agreement within 10 % required.
Run: python 05_verify_independent.py | tee 05_verify_independent_output.txt
"""
import csv
import json
import logging
import math
import os

import numpy as np

logging.disable(logging.WARNING)
HERE = os.path.dirname(os.path.abspath(__file__))
checks = []


def check(name, ok):
    checks.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}")


res = json.load(open(f"{HERE}/pilot_results.json"))
raw = json.load(open(f"{HERE}/raw_counts_batch.json"))["pubs"]
mapping = {e["label"]: e for e in json.load(open(f"{HERE}/job_mapping_pilot.json"))["jobs"]}
pairs = list(csv.DictReader(open(f"{HERE}/pilot_pairs.csv")))
exact = [float(r["k_exact"]) for r in pairs]

# ---- 1. raw counts against the service
from qiskit_ibm_runtime import QiskitRuntimeService
job = QiskitRuntimeService(name="personal").job(mapping["batch"]["job_id"])
result = job.result()
same = 0
for k, pr in enumerate(result):
    d = pr.data
    cnt = [0] * 16
    for bits, c in d[list(d.keys())[0]].get_counts().items():
        cnt[int(bits, 2)] += c
    same += (cnt == raw[k]["counts"])
check(f"raw counts file equals the service's stored counts for all pubs ({same} of {len(raw)})", same == len(raw) == 632)
check("every pub's counts sum to its shots", all(sum(p["counts"]) == p["shots"] for p in raw))
check("shots: 8192 for pubs 0-15 and 616-631, 1024 for pubs 16-615",
      all(raw[k]["shots"] == (8192 if (k < 16 or k >= 616) else 1024) for k in range(632)))
check("job tag and pub count as recorded in the mapping", list(job.tags) == [mapping["batch"]["tag"]] and len(raw) == mapping["batch"]["n_pubs"])

# ---- 2. recompute point estimates
def am_matrix(rows):
    """rows: list of 16 count vectors (prepared state s) -> A[m][s] fraction."""
    A = np.zeros((16, 16))
    for s in range(16):
        tot = sum(rows[s])
        for m in range(16):
            A[m, s] = rows[s][m] / tot
    return A


am1 = [raw[s]["counts"] for s in range(16)]
am2 = [raw[616 + s]["counts"] for s in range(16)]
Apool = am_matrix([[a + b for a, b in zip(am1[s], am2[s])] for s in range(16)])
reps = {name: raw[start:start + 200] for name, start in (("A", 16), ("B", 216), ("C", 416))}
raw_val, corr_val = {}, {}
for name, rows in reps.items():
    raw_val[name], corr_val[name] = [], []
    for k, row in enumerate(rows):
        p = np.array(row["counts"], dtype=float) / row["shots"]
        raw_val[name].append(p[0])
        corr_val[name].append(np.linalg.solve(Apool, p)[0])


def mean_abs(v, e):
    return sum(abs(a - b) for a, b in zip(v, e)) / len(v)


def mean_signed(v, e):
    return sum(a - b for a, b in zip(v, e)) / len(v)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


Rs = []
for name in ("A", "B", "C"):
    pr = res["per_replicate"][name]
    ok = (close(mean_signed(raw_val[name], exact), pr["raw_signed"]) and close(mean_abs(raw_val[name], exact), pr["raw_MAD"])
          and close(mean_signed(corr_val[name], exact), pr["corr_signed"]) and close(mean_abs(corr_val[name], exact), pr["corr_MAD"]))
    check(f"replicate {name}: raw and corrected mean signed deviation and MAD", ok)
    Rs.append(mean_abs(raw_val[name], exact) - mean_abs(corr_val[name], exact))
d = res["decision_primary"]
check("reductions R_A, R_B, R_C and their mean", all(close(a, b) for a, b in zip(Rs, d["R"])) and close(sum(Rs) / 3, d["Rbar"]))
mR = sum(Rs) / 3
sd = math.sqrt(sum((r - mR) ** 2 for r in Rs) / 2)
check("spread of the reduction across replicates (SD, n - 1)", close(sd, d["spread_sd"]))

# scatter control
ew = sum(abs(a - b) for a, b in zip(raw_val["A"], raw_val["B"])) / 200
check("entry-wise mean |A - B|", close(ew, res["scatter"]["AB"]["entrywise_mean_abs_diff"]))
check("|MAD_A - MAD_B|", close(abs(mean_abs(raw_val["A"], exact) - mean_abs(raw_val["B"], exact)), res["scatter"]["AB"]["abs_MAD_diff"]))


def ref(pv, n=1024):
    k = np.arange(n + 1)
    lg = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k])
    tot = 0.0
    for p in pv:
        pm = np.exp(lg + k * math.log(p) + (n - k) * math.log(1 - p))
        tot += float((np.outer(pm, pm) * np.abs(k[:, None] - k[None, :])).sum()) / n
    return tot / len(pv)


check("analytic two-sample reference, p = exact (double sum over the binomial pmf)", close(ref(exact), res["scatter"]["reference_primary"], 1e-9))
phat = [min(max((raw_val["A"][k] + raw_val["B"][k] + raw_val["C"][k]) / 3, 1e-12), 1 - 1e-12) for k in range(200)]
check("analytic two-sample reference, p = mean of A, B, C", close(ref(phat), res["scatter"]["reference_secondary"], 1e-8))

# assignment matrix and drift
sv = np.linalg.svd(Apool, compute_uv=False)
check("pooled condition number and smallest singular value", close(sv[0] / sv[-1], res["assignment"]["cond_pooled"]) and close(sv[-1], res["assignment"]["min_sv_pooled"]))
A1, A2 = am_matrix(am1), am_matrix(am2)
check("AM1 and AM2 condition numbers", close(np.linalg.cond(A1), res["assignment"]["cond_AM1"]) and close(np.linalg.cond(A2), res["assignment"]["cond_AM2"]))
nz = 0
zmax = 0.0
tested = 0
for m in range(16):
    for s in range(16):
        pb = (am1[s][m] + am2[s][m]) / 16384
        if 0 < pb < 1:
            z = (A1[m, s] - A2[m, s]) / math.sqrt(pb * (1 - pb) * (2 / 8192))
            tested += 1
            zmax = max(zmax, abs(z))
            nz += abs(z) > 3
check("drift check: entries tested, largest |z|, count above 3",
      tested == res["drift"]["n_tested"] and close(zmax, res["drift"]["max_abs_z"], 1e-9) and nz == res["drift"]["n_abs_z_gt3"])
check("drift check: largest entry difference", close(float(np.abs(A1 - A2).max()), res["drift"]["max_abs_diff"]))

neg = sum(1 for name in reps for row in reps[name] if (np.linalg.solve(Apool, np.array(row["counts"]) / row["shots"]) < -1e-12).any())
outside = sum(1 for name in reps for v in corr_val[name] if v < 0 or v > 1)
check("fraction of corrected distributions with a negative entry; corrected values outside [0, 1]",
      close(neg / 600, res["corrected"]["frac_distributions_with_negative"]) and close(outside / 600, res["corrected"]["frac_q0_outside_0_1"]))

# ---- 3. bootstrap standard error of the mean reduction with a different generator and seed
rs = np.random.RandomState(2026)
rawm = np.array([raw_val[n] for n in ("A", "B", "C")])
Praw = np.array([[reps[n][k]["counts"] for k in range(200)] for n in ("A", "B", "C")], dtype=float) / 1024
ex = np.array(exact)
c1, c2 = np.array(am1, dtype=float), np.array(am2, dtype=float)
rbar = []
for _ in range(3000):
    idx = rs.randint(0, 200, 200)
    tot = np.zeros((16, 16))
    for c in (c1, c2):
        for s in range(16):
            tot[s] += rs.multinomial(8192, c[s] / c[s].sum())
    Astar = (tot / tot.sum(axis=1, keepdims=True)).T
    row0 = np.linalg.inv(Astar)[0]
    R = np.abs(rawm[:, idx] - ex[idx]).mean(axis=1) - np.abs(Praw[:, idx] @ row0 - ex[idx]).mean(axis=1)
    rbar.append(R.mean())
se2 = float(np.std(rbar, ddof=1))
check(f"bootstrap SE of the mean reduction: this script {se2:.5f}, analysis {d['SE_Rbar']:.5f} (within 10 %)", abs(se2 - d["SE_Rbar"]) <= 0.10 * d["SE_Rbar"])
lo, hi = np.percentile(rbar, [2.5, 97.5])
check(f"95 % interval of the mean reduction: this script [{lo:.4f}, {hi:.4f}], analysis [{d['CI95'][0]:.4f}, {d['CI95'][1]:.4f}] (endpoints within 0.0005)",
      abs(lo - d["CI95"][0]) < 5e-4 and abs(hi - d["CI95"][1]) < 5e-4)
check("decision rule recomputed from this script's quantities", (all(r > 0 for r in Rs) and mR > se2 and mR > sd) == d["clearly_helps"])

print(f"\n{sum(checks)} of {len(checks)} checks passed")
