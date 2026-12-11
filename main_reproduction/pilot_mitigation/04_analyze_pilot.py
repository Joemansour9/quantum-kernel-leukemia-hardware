"""Pilot analysis exactly as defined in PREREGISTRATION.md (sections 4 to 7). Reads raw_counts_batch.json only.

Writes pilot_results.json and pilot_deviation_vs_exact.png. Run: python 04_analyze_pilot.py | tee 04_analyze_pilot_output.txt
"""
import csv
import json
import os

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SHOTS, SHOTS_AM, N = 1024, 8192, 200
REPS = ("A", "B", "C")
B_BOOT, SEED_BOOT = 5000, 7

# ---------------------------------------------------------------- data
pairs = list(csv.DictReader(open(f"{HERE}/pilot_pairs.csv")))
ij = [(int(r["i"]), int(r["j"])) for r in pairs]
bins = np.array([int(r["bin"]) for r in pairs])
exact = np.array([float(r["k_exact"]) for r in pairs])
pubs = json.load(open(f"{HERE}/raw_counts_batch.json"))["pubs"]
assert len(pubs) == 632
C = np.array([p["counts"] for p in pubs], dtype=float)
sh = np.array([p["shots"] for p in pubs])
assert (sh[:16] == SHOTS_AM).all() and (sh[616:] == SHOTS_AM).all() and (sh[16:616] == SHOTS).all()
AM1, AM2 = C[0:16], C[616:632]                      # rows: prepared state s, columns: outcome m
P = np.stack([C[16:216], C[216:416], C[416:616]]) / SHOTS          # (3, 200, 16)
x = P[:, :, 0]


def assignment(counts):
    return (counts / counts.sum(axis=1, keepdims=True)).T           # A[m, s]


A_pool, A1, A2 = assignment(AM1 + AM2), assignment(AM1), assignment(AM2)
Ainv = np.linalg.inv(A_pool)
z = P @ Ainv[0]                                                      # corrected all-zeros value, (3, 200)
Q = P @ Ainv.T                                                       # corrected 16-vectors, (3, 200, 16)

# ---------------------------------------------------------------- helpers


def mad(v, e=exact):
    return np.abs(v - e).mean(axis=-1)


def reduction_stats(xr, zr, e):
    R = mad(xr, e) - mad(zr, e)
    return R, R.mean()


def two_sample_reference(p, n=SHOTS):
    k = np.arange(n + 1)
    out = []
    for pp in p:
        pm = binom.pmf(k, n, pp)
        d = np.convolve(pm, pm[::-1])
        out.append((d * np.abs(np.arange(-n, n + 1))).sum() / n)
    return float(np.mean(out))


def bootstrap(cal_halves, B=B_BOOT, seed=SEED_BOOT):
    """Pairs resampled (same indices for all replicates) and the calibration counts resampled (multinomial per prepared state,
    per half); the corrected values are recomputed from the stored raw 16-outcome counts with the resampled matrix."""
    rng = np.random.default_rng(seed)
    probs = [h / h.sum(axis=1, keepdims=True) for h in cal_halves]
    tots = [h.sum(axis=1).astype(int) for h in cal_halves]
    out = {k: [] for k in ("R", "Rbar", "dMAD_AB", "ew_AB", "ew_AC", "ew_BC", "dMAD_AC", "dMAD_BC")}
    singular = 0
    for _ in range(B):
        idx = rng.integers(0, N, N)
        total = np.zeros((16, 16))
        for h, pr in enumerate(probs):
            for s in range(16):
                total[s] += rng.multinomial(tots[h][s], pr[s])
        Astar = (total / total.sum(axis=1, keepdims=True)).T
        try:
            row0 = np.linalg.inv(Astar)[0]
        except np.linalg.LinAlgError:
            singular += 1
            continue
        e, xs, zs = exact[idx], x[:, idx], P[:, idx] @ row0
        R = mad(xs, e) - mad(zs, e)
        out["R"].append(R); out["Rbar"].append(R.mean())
        m = mad(xs, e)
        out["dMAD_AB"].append(abs(m[0] - m[1])); out["dMAD_AC"].append(abs(m[0] - m[2])); out["dMAD_BC"].append(abs(m[1] - m[2]))
        out["ew_AB"].append(np.abs(xs[0] - xs[1]).mean()); out["ew_AC"].append(np.abs(xs[0] - xs[2]).mean()); out["ew_BC"].append(np.abs(xs[1] - xs[2]).mean())
    res = {k: np.array(v) for k, v in out.items()}
    res["singular"] = singular
    return res


def decision(R, boot):
    se = float(boot["Rbar"].std(ddof=1))
    spread = float(R.std(ddof=1))
    c1, c2, c3 = bool((R > 0).all()), bool(R.mean() > se), bool(R.mean() > spread)
    return {"R": R.tolist(), "Rbar": float(R.mean()), "SE_Rbar": se, "spread_sd": spread,
            "CI95": [float(np.percentile(boot["Rbar"], 2.5)), float(np.percentile(boot["Rbar"], 97.5))],
            "all_positive": c1, "Rbar_gt_SE": c2, "Rbar_gt_spread": c3, "clearly_helps": c1 and c2 and c3}


def verdict(d):
    return "CLEARLY HELPS" if d["clearly_helps"] else "recovered little"


res = {}
print("=== per replicate (200 pairs; deviation = value minus exact kernel) ===")
for r, name in enumerate(REPS):
    print(f"  {name}: raw  mean signed {np.mean(x[r] - exact):+.4f}  MAD {mad(x[r]):.4f}   |  corrected  mean signed {np.mean(z[r] - exact):+.4f}  MAD {mad(z[r]):.4f}   reduction R = {mad(x[r]) - mad(z[r]):+.4f}")
res["per_replicate"] = {n: {"raw_signed": float(np.mean(x[r] - exact)), "raw_MAD": float(mad(x[r])), "corr_signed": float(np.mean(z[r] - exact)),
                            "corr_MAD": float(mad(z[r]))} for r, n in enumerate(REPS)}

# ---------------------------------------------------------------- decision (primary, pooled calibration)
boot = bootstrap([AM1, AM2])
R = mad(x) - mad(z)
dec = decision(R, boot)
res["decision_primary"] = dec
print(f"\n=== decision (primary: direct inversion, pooled assignment matrix; bootstrap B={B_BOOT}, seed {SEED_BOOT}, singular resamples {boot['singular']}) ===")
print(f"  R_A, R_B, R_C = {', '.join(f'{v:+.4f}' for v in dec['R'])}; mean reduction {dec['Rbar']:+.4f}; bootstrap SE {dec['SE_Rbar']:.4f}; spread across replicates (SD) {dec['spread_sd']:.4f}; 95% interval [{dec['CI95'][0]:+.4f}, {dec['CI95'][1]:+.4f}]")
print(f"  criterion 1 (R > 0 in all three): {dec['all_positive']};  2 (mean > SE): {dec['Rbar_gt_SE']};  3 (mean > spread): {dec['Rbar_gt_spread']}  ->  {verdict(dec)}")

# ---------------------------------------------------------------- sensitivity
print("\n=== sensitivity checks (no decision role) ===")
zc = np.clip(z, 0, 1)
Rc = mad(x) - mad(zc)
print(f"  S1 clipped to [0,1]: R = {', '.join(f'{v:+.4f}' for v in Rc)}; mean {Rc.mean():+.4f}")
A_use = A_pool


def cls(p):
    q0 = np.clip(Ainv @ p, 0, None)
    q0 = q0 / q0.sum() if q0.sum() > 0 else np.full(16, 1 / 16)
    f = lambda q: float(np.sum((A_use @ q - p) ** 2))
    g = lambda q: 2 * A_use.T @ (A_use @ q - p)
    r = minimize(f, q0, jac=g, method="SLSQP", bounds=[(0, None)] * 16, constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1, "jac": lambda q: np.ones(16)}],
                 options={"ftol": 1e-12, "maxiter": 500})
    return r.x[0]


zs2 = np.array([[cls(P[r, k]) for k in range(N)] for r in range(3)])
Rs2 = mad(x) - mad(zs2)
print(f"  S2 nonnegative unit-sum least squares: R = {', '.join(f'{v:+.4f}' for v in Rs2)}; mean {Rs2.mean():+.4f}")
res["S1_R"], res["S2_R"] = Rc.tolist(), Rs2.tolist()
for label, Ah, halves in (("AM1 only", A1, [AM1]), ("AM2 only", A2, [AM2])):
    zh = P @ np.linalg.inv(Ah)[0]
    Rh = mad(x) - mad(zh)
    bh = bootstrap(halves, B=2000, seed=SEED_BOOT)
    dh = decision(Rh, bh)
    res[f"decision_{label.replace(' ', '_')}"] = dh
    print(f"  {label}: R = {', '.join(f'{v:+.4f}' for v in Rh)}; mean {Rh.mean():+.4f}; SE {dh['SE_Rbar']:.4f}; spread {dh['spread_sd']:.4f}  ->  {verdict(dh)}")

# ---------------------------------------------------------------- scatter control
print("\n=== scatter control: replicates of the same raw measurement ===")
p_hat = np.clip(x.mean(axis=0), 0, 1)
ref_primary, ref_secondary = two_sample_reference(exact), two_sample_reference(p_hat)
pairs_rc = {"AB": (0, 1), "AC": (0, 2), "BC": (1, 2)}
res["scatter"] = {"reference_primary": ref_primary, "reference_secondary": ref_secondary}
for key, (a, b) in pairs_rc.items():
    ma, mb = mad(x[a]), mad(x[b])
    ew = float(np.abs(x[a] - x[b]).mean())
    se_d, se_ew = float(boot[f"dMAD_{key}"].std(ddof=1)), float(boot[f"ew_{key}"].std(ddof=1))
    exceeds = ew > ref_primary + 2 * se_ew
    tag = "(primary control)" if key == "AB" else "(descriptive)"
    print(f"  raw {key[0]} vs {key[1]} {tag}: |MAD diff| {abs(ma - mb):.4f} (bootstrap SE {se_d:.4f}); entry-wise mean |diff| {ew:.4f} (SE {se_ew:.4f}) vs analytic reference {ref_primary:.5f} (p = exact) / {ref_secondary:.5f} (p = mean of A, B, C)"
          f" -> {'exceeds shot noise by more than 2 SE' if exceeds else 'consistent with shot noise (not above reference + 2 SE)'}")
    res["scatter"][key] = {"abs_MAD_diff": abs(ma - mb), "SE_MAD_diff": se_d, "entrywise_mean_abs_diff": ew, "SE_entrywise": se_ew, "exceeds_reference_by_2SE": bool(exceeds)}

# ---------------------------------------------------------------- assignment matrix and drift
sv = np.linalg.svd(A_pool, compute_uv=False)
print("\n=== assignment matrix ===")
for name, Am in (("pooled", A_pool), ("AM1", A1), ("AM2", A2)):
    s = np.linalg.svd(Am, compute_uv=False)
    off = Am - np.diag(np.diag(Am))
    print(f"  {name}: condition number {s[0] / s[-1]:.3f}; smallest singular value {s[-1]:.4f}; mean diagonal {np.mean(np.diag(Am)):.4f}; largest off-diagonal entry {off.max():.4f}")
res["assignment"] = {"cond_pooled": float(sv[0] / sv[-1]), "cond_AM1": float(np.linalg.cond(A1)), "cond_AM2": float(np.linalg.cond(A2)), "min_sv_pooled": float(sv[-1]),
                     "largest_offdiag_pooled": float((A_pool - np.diag(np.diag(A_pool))).max())}
print("  regularization applied: none (direct inversion)")
pbar = (AM1 + AM2).T / (2 * SHOTS_AM)
d = A1 - A2
with np.errstate(divide="ignore", invalid="ignore"):
    zsc = d / np.sqrt(pbar * (1 - pbar) * (1 / SHOTS_AM + 1 / SHOTS_AM))
zsc = zsc[(pbar > 0) & (pbar < 1)]
n_gt3 = int((np.abs(zsc) > 3).sum())
print(f"  drift check AM1 vs AM2: largest |entry difference| {np.abs(d).max():.4f}; Frobenius norm of the difference {np.linalg.norm(d):.4f}; entries tested {zsc.size}; largest |z| {np.abs(zsc).max():.2f}; entries with |z| > 3: {n_gt3} (about 0.7 expected by chance) -> "
      f"{'readout drift during the run' if n_gt3 > 5 else 'no evidence of readout drift'}")
res["drift"] = {"max_abs_diff": float(np.abs(d).max()), "frobenius": float(np.linalg.norm(d)), "n_tested": int(zsc.size), "max_abs_z": float(np.abs(zsc).max()), "n_abs_z_gt3": n_gt3}

# ---------------------------------------------------------------- corrected distributions
neg_any = (Q < -1e-12).any(axis=-1)
outside = (z < 0) | (z > 1)
print(f"\n=== corrected distributions ===\n  fraction of corrected 16-outcome distributions with any entry below -1e-12: {neg_any.mean():.3f} ({int(neg_any.sum())} of {neg_any.size})")
print(f"  fraction of corrected all-zeros values outside [0, 1]: {outside.mean():.3f} ({int(outside.sum())} of {outside.size})")
res["corrected"] = {"frac_distributions_with_negative": float(neg_any.mean()), "frac_q0_outside_0_1": float(outside.mean())}

# ---------------------------------------------------------------- by bin
print("\n=== by exact-kernel bin (mean over the three replicates; 25 pairs per bin) ===")
print("  bin  exact range           raw signed   raw MAD   corr signed  corr MAD")
rows = []
for b in range(8):
    m = bins == b
    xb, zb, eb = x[:, m], z[:, m], exact[m]
    rows.append((b, eb.min(), eb.max(), float(np.mean(xb - eb)), float(np.mean(np.abs(xb - eb))), float(np.mean(zb - eb)), float(np.mean(np.abs(zb - eb)))))
    print(f"  {b}    {eb.min():.3f}-{eb.max():.3f}   {rows[-1][3]:+.4f}     {rows[-1][4]:.4f}    {rows[-1][5]:+.4f}      {rows[-1][6]:.4f}")
res["by_bin"] = rows

# ---------------------------------------------------------------- main-run values for the same pairs
main = {}
for r_ in csv.reader(open(f"{ROOT}/hardware/completed_pairs.txt")):
    if r_ and r_[0] == "train_train":
        main[(int(r_[1]), int(r_[2]))] = float(r_[3])
xm = np.array([main[p] for p in ij])
print("\n=== cross-session reference: the same 200 pairs in the main run ===")
print(f"  main run: mean signed {np.mean(xm - exact):+.4f}, MAD {mad(xm):.4f};  pilot raw (mean of A, B, C): mean signed {np.mean(x.mean(axis=0) - exact):+.4f}, MAD {mad(x.mean(axis=0)):.4f};  mean |pilot raw mean - main| {np.mean(np.abs(x.mean(axis=0) - xm)):.4f}")
res["main_run_same_pairs"] = {"signed": float(np.mean(xm - exact)), "MAD": float(mad(xm)), "mean_abs_diff_to_pilot_mean": float(np.mean(np.abs(x.mean(axis=0) - xm)))}

json.dump(res, open(f"{HERE}/pilot_results.json", "w"), indent=1)

# ---------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

colors = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
centres = [(r_[1] + r_[2]) / 2 for r_ in rows]
for ax, vals, ttl, key in ((axes[0], x, "raw (unmitigated)", 3), (axes[1], z, "after readout correction (direct inversion)", 5)):
    for r, name in enumerate(REPS):
        ax.scatter(exact, vals[r] - exact, s=9, alpha=0.45, color=colors[name], label=f"replicate {name}", linewidths=0)
    ax.plot(centres, [r_[key] for r_ in rows], color="black", lw=1.6, marker="o", ms=4, label="mean in each bin")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("exact kernel value"); ax.set_title(ttl, fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("measured minus exact"); axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(f"{HERE}/pilot_deviation_vs_exact.png", dpi=200)
print("\nwrote pilot_results.json and pilot_deviation_vs_exact.png")
