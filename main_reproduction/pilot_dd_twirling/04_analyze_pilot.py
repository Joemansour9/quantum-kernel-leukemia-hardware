"""DD / gate-twirling pilot: analysis exactly as defined in PREREGISTRATION.md (sections 4 to 6 and 9).

Reads raw_counts_<label>.json and job_mapping_ddtw.json. The live-test jobs (live_*, pc_*) are not analysed here.
Writes pilot_ddtw_results.json and pilot_ddtw_deviation_vs_exact.png.  Run: python 04_analyze_pilot.py | tee 04_analyze_pilot_output.txt
"""
import csv
import json
import os

import numpy as np
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
N, SHOTS, B_BOOT, SEED = 200, 1024, 5000, 11
ARMS = ("base", "dd", "tw", "ddtw")
TREAT = ("dd", "tw", "ddtw")
NAMES = {"base": "baseline", "dd": "DD (XpXm)", "tw": "gate twirling", "ddtw": "DD + gate twirling"}

pairs = list(csv.DictReader(open(f"{HERE}/pilot_pairs.csv")))
exact = np.array([float(r["k_exact"]) for r in pairs])
bins = np.array([int(r["bin"]) for r in pairs])
mapping = {e["label"]: e for e in json.load(open(f"{HERE}/job_mapping_ddtw.json"))["jobs"]}


def load(label):
    pubs = json.load(open(f"{HERE}/raw_counts_{label}.json"))["pubs"]
    return np.array([p["counts"] for p in pubs], dtype=float), np.array([p["shots"] for p in pubs])


counts, x = {}, {}
for arm in ARMS:
    for rep in (1, 2):
        c, sh = load(f"{arm}_r{rep}")
        assert c.shape == (N, 16) and (sh == SHOTS).all()
        counts[(arm, rep)] = c / SHOTS
        x[(arm, rep)] = c[:, 0] / SHOTS
dev = {k: np.abs(v - exact) for k, v in x.items()}
sig = {k: v - exact for k, v in x.items()}
rng = np.random.default_rng(SEED)
IDX = rng.integers(0, N, size=(B_BOOT, N))                  # the same resampled pair indices for every arm and statistic (paired)


def rule(base, treat, idx=IDX):
    """Registered decision rule. base, treat: lists of (n,) absolute-deviation arrays over the same pairs."""
    base, treat = np.array(base), np.array(treat)
    base_mad = base.mean(axis=1).mean()
    R = base_mad - treat.mean(axis=1)
    Rbar = float(R.mean())
    spread = float(R.std(ddof=1)) if len(R) > 1 else float("nan")
    boots = base[:, idx].mean(axis=2).mean(axis=0) - treat[:, idx].mean(axis=2).mean(axis=0)
    se = float(boots.std(ddof=1))
    full = len(R) == 2 and len(base) == 2
    reduces = bool(full and (R > 0).all() and Rbar > 2 * se and Rbar > spread)
    increases = bool(full and (R < 0).all() and -Rbar > 2 * se and -Rbar > spread)
    return {"R": R.tolist(), "Rbar": Rbar, "SE": se, "spread": spread, "CI95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "class": "reduces" if reduces else ("increases" if increases else "no resolved difference"), "rule_applicable": bool(full)}


def two_sample_reference(p, n=SHOTS):
    k = np.arange(n + 1)
    out = []
    for pp in p:
        pm = binom.pmf(k, n, pp)
        out.append((np.convolve(pm, pm[::-1]) * np.abs(np.arange(-n, n + 1))).sum() / n)
    return float(np.mean(out))


res = {}
cal = {l: mapping[l].get("calibration_last_update") for l in [f"{a}_r{r}" for r in (1, 2) for a in ARMS] + ["am1", "am2"]}
groups = sorted(set(cal.values()))
print("=== jobs and calibration in effect ===")
for l, c in cal.items():
    e = mapping[l]
    print(f"  {l:8s} {e['status']:5s} usage {e['usage_s']} s  spans {e['span_types']}  calibration {c}")
print(f"distinct calibration timestamps over the arm jobs and overlay jobs: {len(groups)}" + ("" if len(groups) == 1 else "  -> results are also reported within each calibration below"))
res["calibration_groups"] = groups

print("\n=== primary metric: MAD of the raw all-zeros frequency (200 pairs), and mean signed deviation ===")
for arm in ARMS:
    print(f"  {NAMES[arm]:20s} MAD {dev[(arm, 1)].mean():.4f}, {dev[(arm, 2)].mean():.4f}    signed {sig[(arm, 1)].mean():+.4f}, {sig[(arm, 2)].mean():+.4f}")
res["per_arm"] = {a: {"MAD": [float(dev[(a, r)].mean()) for r in (1, 2)], "signed": [float(sig[(a, r)].mean()) for r in (1, 2)]} for a in ARMS}
base = [dev[("base", 1)], dev[("base", 2)]]
print(f"  baseline mean MAD {np.mean([b.mean() for b in base]):.4f}")

print(f"\n=== decision rule (bootstrap B={B_BOOT}, seed {SEED}, pairs resampled, paired; criteria: R_i > 0 in both replicates, Rbar > 2 SE, Rbar > spread) ===")
res["decision"] = {}
for arm in TREAT:
    d = rule(base, [dev[(arm, 1)], dev[(arm, 2)]])
    res["decision"][arm] = d
    print(f"  {NAMES[arm]:20s} R_1, R_2 = {d['R'][0]:+.4f}, {d['R'][1]:+.4f}; Rbar {d['Rbar']:+.4f}; SE {d['SE']:.4f}; 2 SE {2 * d['SE']:.4f}; spread {d['spread']:.4f}; 95% interval [{d['CI95'][0]:+.4f}, {d['CI95'][1]:+.4f}]  ->  {d['class'].upper()}")
print("  (a positive Rbar means the arm's MAD is below the baseline's; three comparisons, no multiplicity correction)")

print("\n=== per-bin profile: mean signed deviation / MAD, mean over the two replicates (25 pairs per bin) ===")
print("  bin  exact range      " + "  ".join(f"{NAMES[a]:>22s}" for a in ARMS))
prof = {}
for b in range(8):
    m = bins == b
    row = []
    for a in ARMS:
        s_ = np.mean([sig[(a, r)][m].mean() for r in (1, 2)])
        d_ = np.mean([dev[(a, r)][m].mean() for r in (1, 2)])
        prof[(b, a)] = (float(s_), float(d_))
        row.append(f"{s_:+.4f} / {d_:.4f}".rjust(22))
    print(f"  {b}    {exact[m].min():.3f}-{exact[m].max():.3f}   " + "  ".join(row))
res["by_bin"] = {f"{b}_{a}": v for (b, a), v in prof.items()}
m7 = np.flatnonzero(bins == 7)
rng7 = np.random.default_rng(SEED)
idx7 = rng7.integers(0, len(m7), size=(B_BOOT, len(m7)))
print("  highest-similarity bin (7), treatment minus baseline mean absolute deviation (negative = lower), bootstrap over the 25 pairs:")
res["bin7"] = {}
for arm in TREAT:
    bd = np.mean([dev[("base", r)][m7] for r in (1, 2)], axis=0)
    td = np.mean([dev[(arm, r)][m7] for r in (1, 2)], axis=0)
    boots = (td[idx7] - bd[idx7]).mean(axis=1)
    diff = float((td - bd).mean())
    res["bin7"][arm] = {"diff": diff, "SE": float(boots.std(ddof=1))}
    print(f"    {NAMES[arm]:20s} {diff:+.4f} (bootstrap SE {boots.std(ddof=1):.4f})")

print("\n=== replicate scatter per arm (entry-wise mean |replicate 1 - replicate 2|, 200 pairs) ===")
ref = two_sample_reference(exact)
print(f"  analytic two-sample sampling reference (exact binomial, p = exact kernel value): {ref:.5f}")
res["scatter"] = {"reference": ref}
for arm in ARMS:
    ew = float(np.abs(x[(arm, 1)] - x[(arm, 2)]).mean())
    se = float(np.abs(x[(arm, 1)] - x[(arm, 2)])[IDX].mean(axis=1).std(ddof=1))
    flag = "ADDS VARIANCE (above the reference by more than 2 SE)" if ew > ref + 2 * se else ("below the reference by more than 2 SE" if ew < ref - 2 * se else "consistent with sampling noise")
    res["scatter"][arm] = {"entrywise": ew, "SE": se, "flag": flag}
    print(f"  {NAMES[arm]:20s} {ew:.4f} (bootstrap SE {se:.4f})  {flag}")

# ---------------------------------------------------------------- within each calibration, if there is more than one
if len(groups) > 1:
    print("\n=== within each calibration (descriptive; the rule is applied only when the group holds both replicates of the baseline and of the treatment) ===")
    res["by_calibration"] = {}
    for g in groups:
        labs = {a: [r for r in (1, 2) if cal[f"{a}_r{r}"] == g] for a in ARMS}
        print(f"  calibration {g}: replicates present " + ", ".join(f"{a}:{labs[a]}" for a in ARMS))
        res["by_calibration"][g] = {"replicates": labs}
        for arm in ARMS:
            if labs[arm]:
                print(f"     {NAMES[arm]:20s} MAD {', '.join(f'{dev[(arm, r)].mean():.4f}' for r in labs[arm])}   signed {', '.join(f'{sig[(arm, r)].mean():+.4f}' for r in labs[arm])}")
        if len(labs["base"]) == 2:
            for arm in TREAT:
                if len(labs[arm]) == 2:
                    d = rule([dev[("base", r)] for r in labs["base"]], [dev[(arm, r)] for r in labs[arm]])
                    res["by_calibration"][g][arm] = d
                    print(f"     rule {NAMES[arm]:20s}: Rbar {d['Rbar']:+.4f}, SE {d['SE']:.4f}, spread {d['spread']:.4f} -> {d['class']}")

# ---------------------------------------------------------------- overlay: readout correction with the pooled assignment matrix (descriptive)
am1, _ = load("am1")
am2, _ = load("am2")
A_pool = ((am1 + am2) / (am1 + am2).sum(axis=1, keepdims=True)).T
Ainv = np.linalg.inv(A_pool)
sv = np.linalg.svd(A_pool, compute_uv=False)
pbar = (am1 + am2).T / (am1 + am2).sum(axis=1)
a1, a2 = (am1 / am1.sum(axis=1, keepdims=True)).T, (am2 / am2.sum(axis=1, keepdims=True)).T
with np.errstate(divide="ignore", invalid="ignore"):
    zs = (a1 - a2) / np.sqrt(pbar * (1 - pbar) * (2 / 8192))
zs = zs[(pbar > 0) & (pbar < 1)]
print(f"\n=== overlay (descriptive): readout correction, pooled assignment matrix measured under baseline options ===")
print(f"  condition number {sv[0] / sv[-1]:.3f}; mean diagonal {np.mean(np.diag(A_pool)):.4f}; drift between the two halves: largest |z| {np.abs(zs).max():.2f}, entries with |z| > 3: {int((np.abs(zs) > 3).sum())} of {zs.size}")
res["overlay"] = {"cond": float(sv[0] / sv[-1]), "n_abs_z_gt3": int((np.abs(zs) > 3).sum()), "max_abs_z": float(np.abs(zs).max()), "corrected": {}}
for arm in ARMS:
    zc = [counts[(arm, r)] @ Ainv[0] for r in (1, 2)]
    res["overlay"]["corrected"][arm] = {"MAD": [float(np.abs(z_ - exact).mean()) for z_ in zc], "signed": [float((z_ - exact).mean()) for z_ in zc]}
    print(f"  {NAMES[arm]:20s} corrected MAD {', '.join(f'{np.abs(z_ - exact).mean():.4f}' for z_ in zc)}   signed {', '.join(f'{(z_ - exact).mean():+.4f}' for z_ in zc)}")

json.dump(res, open(f"{HERE}/pilot_ddtw_results.json", "w"), indent=1)

# ---------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
col = {1: "#0072B2", 2: "#D55E00"}
centres = [exact[bins == b].mean() for b in range(8)]
for ax, arm in zip(axes, ARMS):
    for r in (1, 2):
        ax.scatter(exact, sig[(arm, r)], s=8, alpha=0.45, color=col[r], linewidths=0, label=f"replicate {r}")
    ax.plot(centres, [prof[(b, arm)][0] for b in range(8)], color="black", lw=1.6, marker="o", ms=4, label="mean in each bin")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(NAMES[arm], fontsize=11); ax.set_xlabel("exact kernel value")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("measured minus exact (raw)"); axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(f"{HERE}/pilot_ddtw_deviation_vs_exact.png", dpi=200)
print("\nwrote pilot_ddtw_results.json and pilot_ddtw_deviation_vs_exact.png")
