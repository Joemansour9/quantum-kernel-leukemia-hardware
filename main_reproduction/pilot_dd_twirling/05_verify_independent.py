"""Independent verification of the DD / gate-twirling pilot (does not import 04_analyze_pilot.py or ddtw_common.py).

1. The saved raw counts of every analysed job against the counts the service stores for the job; tags, option echo, spans, pub order and circuits.
2. Every reported number recomputed from the raw counts with different code (explicit loops, np.linalg.solve).
3. Bootstrap standard errors recomputed with a different generator and seed (agreement within 10 % required).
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
MAIN = os.path.dirname(HERE)
checks = []


def check(name, ok):
    checks.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}")


res = json.load(open(f"{HERE}/pilot_ddtw_results.json"))
mapping = {e["label"]: e for e in json.load(open(f"{HERE}/job_mapping_ddtw.json"))["jobs"]}
pairs = list(csv.DictReader(open(f"{HERE}/pilot_pairs.csv")))
exact = np.array([float(r["k_exact"]) for r in pairs])
bins = np.array([int(r["bin"]) for r in pairs])
ARMS = ("base", "dd", "tw", "ddtw")
labels = [f"{a}_r{r}" for r in (1, 2) for a in ARMS] + ["am1", "am2"]
INTENDED = {"base": (False, False), "dd": (True, False), "tw": (False, True), "ddtw": (True, True)}


def intended(label):
    arm = label.rsplit("_", 1)[0] if label not in ("am1", "am2") else "base"
    dd, tw = INTENDED[arm]
    o = {"default_shots": 1024, "dynamical_decoupling": {"enable": dd}, "twirling": {"enable_gates": tw, "enable_measure": False}}
    if dd:
        o["dynamical_decoupling"]["sequence_type"] = "XpXm"
    if tw:
        o["twirling"].update({"num_randomizations": 16, "shots_per_randomization": 64})
    return o, tw


def sub(exp, got):
    if isinstance(exp, dict):
        return isinstance(got, dict) and all(k in got and sub(v, got[k]) for k, v in exp.items())
    return exp == got


# ---- 1. raw counts and job metadata against the service
from qiskit_ibm_runtime import QiskitRuntimeService
svc = QiskitRuntimeService(name="personal")
X = np.load(f"{MAIN}/X_train.npy") * float(open(f"{MAIN}/chosen_angle_scale.txt").read().strip())
vals = [list(X[int(r["i"])]) + list(X[int(r["j"])]) for r in pairs]
raw = {}
all_same = all_opts = all_spans = all_pubs = all_circ = True
for lab in labels:
    e = mapping[lab]
    job = svc.job(e["job_id"])
    result = job.result()
    saved = json.load(open(f"{HERE}/raw_counts_{lab}.json"))["pubs"]
    raw[lab] = np.array([p["counts"] for p in saved], dtype=float)
    for k, pr in enumerate(result):
        d = pr.data
        cnt = [0] * 16
        for bits, c in d[list(d.keys())[0]].get_counts().items():
            cnt[int(bits, 2)] += c
        if cnt != saved[k]["counts"]:
            all_same = False
    opt, tw = intended(lab)
    all_opts &= (list(job.tags) == [e["tag"]]) and sub(opt, job.inputs.get("options", {}))
    spans = result.metadata["execution"]["execution_spans"]
    seq = getattr(spans, "spans", None)
    names = [type(s).__name__ for s in (list(spans) if seq is None else list(seq))]
    all_spans &= (any("Twirled" in n for n in names) == tw)
    inp = job.inputs["pubs"]
    if lab in ("am1", "am2"):
        all_pubs &= (len(inp) == 16 and all(p[2] == 8192 for p in inp) and all(sum(r) == 8192 for r in raw[lab]))
    else:
        pubs_ok = len(inp) == 200 and all(p[2] == 1024 for p in inp) and all(sum(r) == 1024 for r in raw[lab])
        pubs_ok &= all(np.allclose(np.asarray(inp[k][1], dtype=float).ravel(), vals[k]) for k in range(200))
        all_pubs &= pubs_ok
        for p in inp[:200:20] + [inp[-1]]:
            qc = p[0]
            used = sorted({qc.find_bit(q).index for inst in qc.data for q in inst.qubits if inst.operation.name != "barrier"})
            all_circ &= (qc.count_ops().get("cz", 0) == 10 and qc.depth() == 73 and used == [0, 1, 2, 3])
check("saved raw counts equal the service's stored counts for every pub of the 10 analysed jobs", all_same)
check("tags and option echo as intended for all 10 jobs (baseline arms echo DD and twirling disabled)", all_opts)
check("twirled spans appear in exactly the twirled arms", all_spans)
check("pub counts, shots per pub (1024; 8192 for the overlay), pair order and parameter values as registered", all_pubs)
check("job-input circuits: 10 CZ, depth 73, qubits 0 to 3 (sampled pubs of every pair job)", all_circ)
check("a calibration timestamp is recorded for every analysed job", all(mapping[l].get("calibration_last_update") for l in labels))
check("cumulative QPU time of the pilot (live test included) is below 900 s", sum((e.get("usage_s") or 0) for e in mapping.values()) < 900)

# ---- 2. recompute point estimates
x = {(a, r): [raw[f"{a}_r{r}"][k][0] / 1024 for k in range(200)] for a in ARMS for r in (1, 2)}


def mad(v):
    return sum(abs(a - b) for a, b in zip(v, exact)) / 200


def signed(v):
    return sum(a - b for a, b in zip(v, exact)) / 200


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


ok = True
for a in ARMS:
    for r in (1, 2):
        ok &= close(mad(x[(a, r)]), res["per_arm"][a]["MAD"][r - 1]) and close(signed(x[(a, r)]), res["per_arm"][a]["signed"][r - 1])
check("MAD and mean signed deviation of every arm and replicate", ok)
bmad = (mad(x[("base", 1)]) + mad(x[("base", 2)])) / 2
rs = np.random.RandomState(2027)
for arm in ("dd", "tw", "ddtw"):
    R = [bmad - mad(x[(arm, r)]) for r in (1, 2)]
    Rbar = sum(R) / 2
    spread = abs(R[0] - R[1]) / math.sqrt(2)
    d = res["decision"][arm]
    check(f"{arm}: R_1, R_2, Rbar and spread recomputed", close(R[0], d["R"][0]) and close(R[1], d["R"][1]) and close(Rbar, d["Rbar"]) and close(spread, d["spread"]))
    base = np.array([[abs(v - e) for v, e in zip(x[("base", r)], exact)] for r in (1, 2)])
    tr = np.array([[abs(v - e) for v, e in zip(x[(arm, r)], exact)] for r in (1, 2)])
    boots = []
    for _ in range(3000):
        idx = rs.randint(0, 200, 200)
        boots.append(base[:, idx].mean() - tr[:, idx].mean())
    se = float(np.std(boots, ddof=1))
    check(f"{arm}: bootstrap SE {se:.5f} (this script) against {d['SE']:.5f} (analysis), within 10 %", abs(se - d["SE"]) <= 0.10 * d["SE"])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    check(f"{arm}: 95% interval [{lo:+.4f}, {hi:+.4f}] against [{d['CI95'][0]:+.4f}, {d['CI95'][1]:+.4f}] (endpoints within 0.0005)", abs(lo - d["CI95"][0]) < 5e-4 and abs(hi - d["CI95"][1]) < 5e-4)
    reduces = R[0] > 0 and R[1] > 0 and Rbar > 2 * se and Rbar > spread
    increases = R[0] < 0 and R[1] < 0 and -Rbar > 2 * se and -Rbar > spread
    cls = "reduces" if reduces else ("increases" if increases else "no resolved difference")
    check(f"{arm}: classification recomputed ('{cls}') equals the analysis ('{d['class']}')", cls == d["class"])


def ref(pv, n=1024):
    k = np.arange(n + 1)
    lg = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k])
    tot = 0.0
    for p in pv:
        pm = np.exp(lg + k * math.log(p) + (n - k) * math.log(1 - p))
        tot += float((np.outer(pm, pm) * np.abs(k[:, None] - k[None, :])).sum()) / n
    return tot / len(pv)


check("analytic two-sample reference (double sum over the binomial pmf)", close(ref(list(exact)), res["scatter"]["reference"], 1e-9))
check("entry-wise replicate scatter of every arm", all(close(sum(abs(a - b) for a, b in zip(x[(arm, 1)], x[(arm, 2)])) / 200, res["scatter"][arm]["entrywise"]) for arm in ARMS))
ok = True
for b in range(8):
    for a in ARMS:
        m = [k for k in range(200) if bins[k] == b]
        s_ = np.mean([sum(x[(a, r)][k] - exact[k] for k in m) / len(m) for r in (1, 2)])
        d_ = np.mean([sum(abs(x[(a, r)][k] - exact[k]) for k in m) / len(m) for r in (1, 2)])
        ok &= close(s_, res["by_bin"][f"{b}_{a}"][0]) and close(d_, res["by_bin"][f"{b}_{a}"][1])
check("per-bin profile (signed deviation and MAD, 8 bins x 4 arms)", ok)
m7 = [k for k in range(200) if bins[k] == 7]
ok = True
for arm in ("dd", "tw", "ddtw"):
    diff = np.mean([sum(abs(x[(arm, r)][k] - exact[k]) for k in m7) / 25 for r in (1, 2)]) - np.mean([sum(abs(x[("base", r)][k] - exact[k]) for k in m7) / 25 for r in (1, 2)])
    ok &= close(diff, res["bin7"][arm]["diff"])
check("highest-similarity bin: treatment minus baseline MAD", ok)

# overlay
am = (raw["am1"] + raw["am2"])
A = np.zeros((16, 16))
for s in range(16):
    for m_ in range(16):
        A[m_, s] = am[s][m_] / am[s].sum()
ok = True
for arm in ARMS:
    for r in (1, 2):
        z = [np.linalg.solve(A, raw[f"{arm}_r{r}"][k] / 1024)[0] for k in range(200)]
        ok &= close(mad(z), res["overlay"]["corrected"][arm]["MAD"][r - 1], 1e-8) and close(signed(z), res["overlay"]["corrected"][arm]["signed"][r - 1], 1e-8)
check("overlay: readout-corrected MAD and signed deviation of every arm and replicate (np.linalg.solve)", ok)
sv = np.linalg.svd(A, compute_uv=False)
check("overlay: condition number", close(sv[0] / sv[-1], res["overlay"]["cond"]))
print(f"\n{sum(checks)} of {len(checks)} checks passed")
