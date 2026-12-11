"""Resolution of the DD / twirling pilot, computed before any job (PREREGISTRATION.md, section 6).

Uses only the saved raw counts of the three identical unmitigated replicates of the readout pilot
(../pilot_mitigation/raw_counts_batch.json, pubs 16-615) and the exact kernel values of pilot_pairs.csv.
Question: with independent sampling noise, what standard error does the registered statistic have, and what is the
smallest treatment-minus-baseline difference of the mean absolute deviation (MAD) that the design can resolve?

Registered statistic: Rbar = mean MAD of the two baseline replicates minus mean MAD of the two replicates of a treatment arm.
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "pilot_mitigation")
N, SHOTS = 200, 1024
rows = list(csv.DictReader(open(f"{HERE}/pilot_pairs.csv")))
exact = np.array([float(r["k_exact"]) for r in rows])
pubs = json.load(open(f"{SRC}/raw_counts_batch.json"))["pubs"]
x = np.array([[pubs[16 + 200 * r + k]["counts"][0] / SHOTS for k in range(N)] for r in range(3)])      # (3 replicates, 200 pairs)
dev = np.abs(x - exact)                                                                                    # per-pair absolute deviation
mad = dev.mean(axis=1)

# (a) analytic, sampling noise only: per-pair variance of |x - e| from the three identical replicates
v = dev.var(axis=0, ddof=1)
s = float(np.sqrt(v.sum()) / N)                    # SE of one replicate's MAD from sampling noise alone
print(f"saved replicates: MAD = {mad[0]:.4f}, {mad[1]:.4f}, {mad[2]:.4f}")
print(f"per-pair sampling SD of |x - e|, averaged over pairs (root mean variance): {np.sqrt(v.mean()):.4f}")
print(f"(a) SE of one replicate's MAD, sampling noise only: s = {s:.5f}")
print(f"    registered design (2 baseline vs 2 treatment replicates): SE(Rbar) = sqrt(s^2/2 + s^2/2) = s = {s:.5f}")

# (b) emulation: pair-resampling bootstrap of a null comparison (baseline = replicates A, B; 'treatment' = replicate C, and permutations)
rng = np.random.default_rng(11)
ses = []
for t in range(3):
    b = [i for i in range(3) if i != t]
    R = [dev[b].mean(axis=0).mean() - dev[t].mean()]
    boots = []
    for _ in range(5000):
        idx = rng.integers(0, N, N)
        boots.append(dev[b][:, idx].mean() - dev[t][idx].mean())
    ses.append(float(np.std(boots, ddof=1)))
    print(f"(b) null emulation, replicate {'ABC'[t]} as 'treatment', other two as baseline: Rbar = {R[0]:+.5f}, pair-bootstrap SE (1 vs 2 replicates) = {ses[-1]:.5f}")
se_1v2 = float(np.mean(ses))
se_2v2 = se_1v2 * np.sqrt(1.0 / 1.5)
print(f"    mean bootstrap SE (1 vs 2): {se_1v2:.5f}; scaled to the registered 2 vs 2 design (variance 1 vs 2 is 1.5 s^2, 2 vs 2 is 1.0 s^2): {se_2v2:.5f}")
se_design = max(s, se_2v2)
print(f"\nexpected SE(Rbar) of the registered design (larger of the two): {se_design:.5f}")
print(f"smallest reduction that passes the registered 2-SE criterion: 2 x SE = {2 * se_design:.5f} (mean absolute deviation units)")
print(f"for scale: the saved replicates' MAD is about {mad.mean():.4f}, so this is {100 * 2 * se_design / mad.mean():.1f} % of it")
print(f"expected spread (SD of the two per-replicate reductions) under no difference: about s x sqrt(2/pi) = {s * np.sqrt(2 / np.pi):.5f}")
json.dump({"s_single_replicate_MAD_sampling_only": s, "SE_boot_1v2_mean": se_1v2, "SE_boot_2v2_scaled": float(se_2v2), "SE_design": se_design, "min_resolvable_reduction_2SE": 2 * se_design},
          open(f"{HERE}/resolution.json", "w"), indent=1)
