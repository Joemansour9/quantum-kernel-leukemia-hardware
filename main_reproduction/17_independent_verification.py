"""
Step 17 - Independent recomputation of the manuscript's reported figures.

Every value is recomputed directly from the raw data (expression_log.csv, labels.csv, saved arrays, the hardware pair
files, per-split CSV, job records) with code written separately from the original analysis scripts' printing paths, then
compared with the value the manuscript prints (assets/numbers.tex, which is parsed from the saved output files).
Any mismatch is listed. Exit code 1 if any mismatch.
"""
import csv
import json
import os
import re
import sys
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
from qiskit.quantum_info import Statevector
import pipeline_utils as U

D = U.D
HW = os.path.join(os.path.dirname(D), "hardware")
NUMS = {k: v for k, v in re.findall(r"\\newcommand\{\\Num([A-Za-z]+)\}\{([^}]*)\}", open(os.path.join(os.path.dirname(D), "manuscript", "assets", "numbers.tex"), encoding="utf-8").read())}
results = []


def clean(s):
    return s.replace("$-$", "-").replace("+", "")


def chk(name, computed, nd=None, exact=False):
    exp = clean(NUMS[name])
    if exact:
        got = str(computed)
    else:
        got = f"{computed:.{nd}f}"
    ok = got == exp
    results.append((name, got, exp, ok))


# ------------------------------------------------------------ data
X, ybin = U.load_expression()
lab = pd.read_csv(f"{D}/labels.csv", index_col=0)["cancer"]
chk("Npatients", X.shape[0], exact=True); chk("Ngenes", X.shape[1], exact=True)
chk("NALL", int((lab == "ALL").sum()), exact=True); chk("NAML", int((lab == "AML").sum()), exact=True)
itr, ite = U.split_indices(ybin, 42)
chk("Ntrain", len(itr), exact=True); chk("Ntest", len(ite), exact=True)
chk("NtrainALL", int((ybin[itr] == 0).sum()), exact=True); chk("NtrainAML", int((ybin[itr] == 1).sum()), exact=True)
chk("NtestALL", int((ybin[ite] == 0).sum()), exact=True); chk("NtestAML", int((ybin[ite] == 1).sum()), exact=True)
F = U.build_features(X, ybin, itr, ite)
from sklearn.preprocessing import StandardScaler
sc = StandardScaler(); top = F["top_genes"]
tr_std = sc.fit_transform(X.iloc[itr][top].values); pca = PCA(n_components=4, random_state=42).fit(tr_std)
for i, k in enumerate("ABCD"):
    chk(f"EVR{k}", pca.explained_variance_ratio_[i], 3)
chk("EVRcum", pca.explained_variance_ratio_.sum(), 3)
Xtr_a, Xte_a = F["angles_train"], F["angles_test"]
ytr, yte = ybin[itr], ybin[ite]
chk("Noutofrange", int(((Xte_a < -np.pi) | (Xte_a > np.pi)).sum()), exact=True); chk("Nangvalues", Xte_a.size, exact=True)
assert np.allclose(Xtr_a, np.load(f"{D}/X_train.npy"), atol=1e-9) and np.allclose(Xte_a, np.load(f"{D}/X_test.npy"), atol=1e-9)

# ------------------------------------------------------------ quantum kernels (exact statevector)
def states(fm, A):
    ps = list(fm.parameters)
    return np.array([Statevector(fm.assign_parameters(dict(zip(ps, a)))).data for a in A])
def kern(SA, SB):
    return np.abs(SA.conj() @ SB.T) ** 2
ZZ = ZZFeatureMap(4, reps=1, entanglement="linear"); Z = ZFeatureMap(4, reps=1)
SC = float(open(f"{D}/chosen_angle_scale.txt").read())
assert SC == 0.05
SZtr, SZte = states(ZZ, Xtr_a * SC), states(ZZ, Xte_a * SC)
Kex_tr, Kex_te = kern(SZtr, SZtr), kern(SZte, SZtr)
Kns_tr, Kns_te = np.load(f"{D}/K_train_noisy.npy"), np.load(f"{D}/K_test_noisy.npy")
Khw_tr, Khw_te = np.load(f"{D}/K_train_hardware_full.npy"), np.load(f"{D}/K_test_hardware_full.npy")
off = ~np.eye(54, dtype=bool)


def wilson(k, m, z=1.959964):
    p = k / m; den = 1 + z * z / m; c = (p + z * z / (2 * m)) / den
    h = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return c - h, c + h


preds = {}
for nm, (Ktr, Kte) in {"ex": (Kex_tr, Kex_te), "ns": (Kns_tr, Kns_te), "hw": (Khw_tr, Khw_te)}.items():
    preds[nm] = SVC(kernel="precomputed", C=1.0).fit(Ktr, ytr).predict(Kte)
accs = {k: accuracy_score(yte, p) for k, p in preds.items()}
assert len(set(round(a, 12) for a in accs.values())) == 1
p = preds["hw"]
chk("AccAll", accs["hw"], 3); chk("FoneAll", f1_score(yte, p), 3)
lo, hi = wilson(int((p == yte).sum()), len(yte)); chk("CIlo", lo, 3); chk("CIhi", hi, 3)
chk("NcorrectAll", int((p == yte).sum()), exact=True)
tn, fp, fn, tp = confusion_matrix(yte, p).ravel()
chk("TN", tn, exact=True); chk("FP", fp, exact=True); chk("FN", fn, exact=True); chk("TP", tp, exact=True)
chk("NagreeAll", int(((preds["ex"] == preds["ns"]) & (preds["ns"] == preds["hw"])).sum()), exact=True)
chk("MisIdx", int(np.where(p != yte)[0][0]), exact=True)
assert (preds["ex"] != yte).sum() == 1 and (preds["ns"] != yte).sum() == 1

for nm, K in (("Ex", Kex_tr), ("Ns", Kns_tr), ("Hw", Khw_tr)):
    chk(f"Mean{nm}", K[off].mean(), 4); chk(f"Std{nm}", K[off].std(), 4)
chk("Npairs", int(off.sum()), exact=True)
N = 1024
shot1 = lambda Kex, m: float((np.sqrt(Kex[m] * (1 - Kex[m]) / N) * np.sqrt(2 / np.pi)).mean())
for nm, K in (("Ns", Kns_tr), ("Hw", Khw_tr)):
    d = np.abs(K - Kex_tr)[off]
    chk(f"Dev{nm}", d.mean(), 4); chk(f"Max{nm}", d.max(), 4)
chk("ShotOnly", shot1(Kex_tr, off), 4); chk("ShotOnlyTwo", shot1(Kex_tr, off) * np.sqrt(2), 4)
chk("DevRatioHw", np.abs(Khw_tr - Kex_tr)[off].mean() / shot1(Kex_tr, off), 1)
chk("DevHwNs", np.abs(Khw_tr - Kns_tr)[off].mean(), 4)
for key, Ks in (("Hw", Khw_tr), ("Ns", Kns_tr)):   # eigenvalues of the sampled training matrices
    ev = np.linalg.eigvalsh((Ks + Ks.T) / 2); chk(f"NegEig{key}", int((ev < -1e-10).sum()), exact=True); chk(f"MinEig{key}", ev.min(), 3)
chk("PairedHwNs", (Khw_tr - Kns_tr)[off].mean(), 4); chk("BiasNs", (Kns_tr - Kex_tr)[off].mean(), 4); chk("BiasHw", (Khw_tr - Kex_tr)[off].mean(), 4)
allm = np.ones(Kex_te.shape, bool)
chk("DevTestNs", np.abs(Kns_te - Kex_te).mean(), 4); chk("DevTestHw", np.abs(Khw_te - Kex_te).mean(), 4); chk("ShotOnlyTest", shot1(Kex_te, allm), 4)

# ------------------------------------------------------------ product-state kernel on hardware
SZ = states(Z, Xtr_a * SC); KZex = kern(SZ, SZ)
rows = [(r[0], int(r[1]), int(r[2]), float(r[3])) for r in csv.reader(open(f"{HW}/completed_pairs_zfeaturemap_ablation.txt")) if r]
KZhw = np.eye(54)
for t, i, j, v in rows:
    KZhw[i, j] = KZhw[j, i] = v
chk("ZhwMean", KZhw[off].mean(), 4); chk("ZhwStd", KZhw[off].std(), 4); chk("ZhwDev", np.abs(KZhw - KZex)[off].mean(), 4)
chk("ZhwMax", np.abs(KZhw - KZex)[off].max(), 4); chk("ShotOnlyZ", shot1(KZex, off), 4)
chk("ZkernMeanIdeal", KZex[off].mean(), 4); chk("ZkernStdIdeal", KZex[off].std(), 4)
assert np.allclose(KZhw, np.load(f"{D}/K_train_hardware_zfeaturemap.npy")) and np.allclose(Khw_tr, Khw_tr.T)
# hardware ZZ matrix rebuilt from the pair file (independent of 07)
rowsZZ = [(r[0], int(r[1]), int(r[2]), float(r[3])) for r in csv.reader(open(f"{HW}/completed_pairs.txt")) if r]
Ktr_b, Kte_b = np.eye(54), np.zeros((18, 54))
for t, i, j, v in rowsZZ:
    if t == "train_train": Ktr_b[i, j] = Ktr_b[j, i] = v
    else: Kte_b[j, i] = v
assert np.allclose(Ktr_b, Khw_tr) and np.allclose(Kte_b, Khw_te), "K_*_hardware_full does not match completed_pairs.txt"


# ------------------------------------------------------------ CV helpers
def cvK(K, y, seed):
    s = []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(K, y):
        pr = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr]).predict(K[np.ix_(va, tr)])
        s.append(accuracy_score(y[va], pr))
    return float(np.mean(s))


# scale sweep (seed 42 CV) vs 03c output
sweep_txt = open(f"{D}/03c_scale_sweep_output.txt", encoding="utf-8", errors="replace").read()
rows03 = {float(a): (float(b), float(c), float(d), float(e), float(f)) for a, b, c, d, e, f in re.findall(
    r"scale=([\d.]+)\s+offdiag\(mean=([\d.]+) std=([\d.]+)\)\s+cv_acc=([\d.]+)\s+test_acc=([\d.]+) test_f1=([\d.]+)", sweep_txt)}
SCALES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
zz_cv42, z_cv5, zz_cv5 = {}, {}, {}
SEEDS = [42, 0, 1, 7, 123]
for s in SCALES:
    Str, Ste = states(ZZ, Xtr_a * s), states(ZZ, Xte_a * s)
    K, Kt = kern(Str, Str), kern(Ste, Str)
    got = (K[off].mean(), K[off].std(), cvK(K, ytr, 42), accuracy_score(yte, SVC(kernel="precomputed").fit(K, ytr).predict(Kt)),
           f1_score(yte, SVC(kernel="precomputed").fit(K, ytr).predict(Kt), zero_division=0))
    exp = rows03[s]
    ok = all(f"{g:.3f}" == f"{e:.3f}" for g, e in zip(got, exp))
    results.append((f"03c row s={s}", [f"{g:.3f}" for g in got], [f"{e:.3f}" for e in exp], ok))
    zz_cv5[s] = float(np.mean([cvK(K, ytr, sd) for sd in SEEDS]))
    Sz = states(Z, Xtr_a * s); Kz = kern(Sz, Sz)
    z_cv5[s] = float(np.mean([cvK(Kz, ytr, sd) for sd in SEEDS]))
    if s == 0.05:
        chk("ScaleFiveMean", K[off].mean(), 3); chk("ScaleFiveStd", K[off].std(), 3)
    if s == 0.1:
        chk("ScaleTenCV", cvK(K, ytr, 42), 3); chk("ScaleTenMean", K[off].mean(), 3)
    zz_cv42[s] = cvK(K, ytr, 42)
chk("ScaleMaxCV", max(zz_cv42.values()), 3); chk("ScaleMinCV", min(zz_cv42.values()), 3)
chk("BestScale", f"{min(s for s in SCALES if zz_cv42[s] == max(zz_cv42.values())):.2f}", exact=True)
chk("ZZbestCV", max(zz_cv5.values()), 3); chk("ZbestCV", max(z_cv5.values()), 3)
chk("ZZbestScale", f"{max(zz_cv5, key=zz_cv5.get):.2f}", exact=True)
chk("ZgeCount", sum(c >= 0.98 for c in z_cv5.values()), exact=True); chk("ZZgeCount", sum(c >= 0.98 for c in zz_cv5.values()), exact=True)
chk("ZZCVsweepFive", zz_cv5[0.05], 3); chk("ZCVsweepFive", z_cv5[0.05], 3); chk("ZZCVsweepTen", zz_cv5[0.1], 3)

# concentration at the full angle range (03b first configuration)
S1 = states(ZZ, Xtr_a); S1t = states(ZZ, Xte_a); K1, K1t = kern(S1, S1), kern(S1t, S1)
pr1 = SVC(kernel="precomputed").fit(K1, ytr).predict(K1t)
chk("ConcMean", K1[off].mean(), 3); chk("ConcStd", K1[off].std(), 3); chk("ConcAcc", accuracy_score(yte, pr1), 3); chk("ConcFone", f1_score(yte, pr1, zero_division=0), 3)

# ------------------------------------------------------------ entanglement ablation (sim + hardware)
def ablation(Kzz, Kz_):
    zz = [cvK(Kzz, ytr, s) for s in SEEDS]; zk = [cvK(Kz_, ytr, s) for s in SEEDS]
    return np.array(zz), np.array(zk)
S5z = states(ZZ, Xtr_a * 0.05); S5 = states(Z, Xtr_a * 0.05); S10z = states(ZZ, Xtr_a * 0.10); S10 = states(Z, Xtr_a * 0.10)
a5, b5 = ablation(kern(S5z, S5z), kern(S5, S5)); a10, b10 = ablation(kern(S10z, S10z), kern(S10, S10)); ah, bh = ablation(Khw_tr, KZhw)
d5, d10, dh = a5 - b5, a10 - b10, ah - bh
chk("SimAblFiveMean", d5.mean(), 4); chk("SimAblFiveLo", d5.min(), 4); chk("SimAblFiveHi", d5.max(), 4); chk("SimAblFiveBetter", int((d5 > 1e-9).sum()), exact=True)
chk("SimAblTenMean", d10.mean(), 4); chk("SimAblTenLo", d10.min(), 4); chk("SimAblTenHi", d10.max(), 4); chk("SimAblTenWorse", int((d10 < -1e-9).sum()), exact=True)
chk("HwAblMean", dh.mean(), 4); chk("HwAblLo", dh.min(), 4); chk("HwAblHi", dh.max(), 4); chk("HwAblBetter", int((dh > 1e-9).sum()), exact=True)
chk("HwZZcvLo", ah.min(), 3); chk("HwZZcvHi", ah.max(), 3); chk("HwZcvLo", bh.min(), 3); chk("HwZcvHi", bh.max(), 3)
chk("SimZZFiveCVLo", a5.min(), 3); chk("SimZZFiveCVHi", a5.max(), 3); chk("SimZFiveCVLo", b5.min(), 3); chk("SimZFiveCVHi", b5.max(), 3)
chk("SimZZTenCVLo", a10.min(), 3); chk("SimZZTenCVHi", a10.max(), 3); chk("SimZTenCV", b10.min(), 3); assert abs(b10.min() - b10.max()) < 1e-12
def offc(a, b): return float(np.corrcoef(a[off], b[off])[0, 1])
from sklearn.metrics.pairwise import cosine_similarity
for tag, A, B, s in (("Five", kern(S5z, S5z), kern(S5, S5), 0.05), ("Ten", kern(S10z, S10z), kern(S10, S10), 0.10)):
    C = cosine_similarity(Xtr_a * s)
    chk(f"CorrZZcos{tag}", offc(A, C), 4); chk(f"CorrZcos{tag}", offc(B, C), 4); chk(f"CorrZZZ{tag}", offc(A, B), 4)

# ------------------------------------------------------------ split robustness (from the per-split CSV)
R = list(csv.DictReader(open(f"{D}/13_split_robustness_rows.csv")))
col = lambda k: np.array([float(r[k]) for r in R])
chk("Nsplits", len(R), exact=True)
qn, qf, rb = col("q_nested_acc"), col("q_fixed_acc"), col("rbf_default_acc")
chk("SplitQmean", qn.mean(), 3); chk("SplitQfixedMean", qf.mean(), 3); chk("SplitQsd", qn.std(ddof=1), 3); chk("SplitRBFmean", rb.mean(), 3)
cm = [col(k).mean() for k in ("rbf_default_acc", "rbf_tuned_acc", "logreg_top40_acc", "rf_top40_acc")]
chk("SplitClassMin", min(cm), 3); chk("SplitClassMax", max(cm), 3)
dd = qn - rb
chk("PairedNested", dd.mean(), 4); chk("NestBetter", int((dd > 1e-9).sum()), exact=True); chk("NestEqual", int((abs(dd) <= 1e-9).sum()), exact=True); chk("NestWorse", int((dd < -1e-9).sum()), exact=True)
chk("PairedFixed", (qf - rb).mean(), 4)
sc_ = col("nested_scale")
for k, v in (("Five", 0.05), ("Ten", 0.1), ("Fifteen", 0.15), ("Twenty", 0.2)):
    chk(f"ScaleChoice{k}", int((abs(sc_ - v) < 1e-9).sum()), exact=True)
r42 = qf[[int(r["seed"]) for r in R].index(42)]
chk("SeedFortyLower", int(round(100 * (qf < r42).mean())), exact=True); chk("SeedFortyEqual", int(round(100 * (qf == r42).mean())), exact=True)

# ------------------------------------------------------------ hardware records
mm = json.load(open(f"{HW}/job_pair_mapping.json"))["jobs"]; ma = json.load(open(f"{HW}/job_mapping_zfeaturemap_ablation.json"))["jobs"]
chk("NjobsMain", len(mm), exact=True); chk("NjobsAbl", len(ma), exact=True); chk("Njobs", len(mm) + len(ma), exact=True)
chk("NcircMain", sum(j["n_circuits"] for j in mm), exact=True); chk("NcircAbl", sum(j["n_circuits"] for j in ma), exact=True)
chk("NcircTotal", sum(j["n_circuits"] for j in mm + ma), exact=True)
cj = json.load(open(f"{HW}/calibration/calibration_in_effect_per_job.json"))
chk("NregMain", len({r["calibration_last_update"] for r in cj if r["set"].startswith("main")}), exact=True)
chk("NregAbl", len({r["calibration_last_update"] for r in cj if r["set"].startswith("abl")}), exact=True)
chk("NregTotal", len({r["calibration_last_update"] for r in cj}), exact=True)
# per-regime bias recomputed from raw pair files
cal = {r["job_id"]: r["calibration_last_update"] for r in cj}
bias = {}
for kind, rr, jobs in (("ZZ", rowsZZ, mm), ("Z", rows, ma)):
    for jb in jobs:
        a, b = jb["completed_pairs_rows"]
        ex = np.array([(Kex_tr[i, j] if t == "train_train" else Kex_te[j, i]) if kind == "ZZ" else KZex[i, j] for t, i, j, v in rr[a:b]])
        hv = np.array([v for t, i, j, v in rr[a:b]])
        bias.setdefault((kind, cal[jb["job_id"]]), []).append(((hv - ex).sum(), len(hv)))
bz = {k: sum(s for s, n in v) / sum(n for s, n in v) for k, v in bias.items()}
nz = {k: sum(n for s, n in v) for k, v in bias.items()}
zzv = [v for (k, c), v in bz.items() if k == "ZZ"]; zv = [v for (k, c), v in bz.items() if k == "Z"]
chk("BiasZZlo", min(zzv), 3); chk("BiasZZhi", max(zzv), 3); chk("BiasZlo", min(zv), 3); chk("BiasZhi", max(zv), 3)
big = [v for (k, c), v in bz.items() if k == "ZZ" and nz[(k, c)] >= 100]
chk("BiasZZbigLo", min(big), 3); chk("BiasZZbigHi", max(big), 3)
q1 = [r["qubits"]["1"]["readout_error"] for r in cj]
chk("QoneReadMax", max(q1), 4); chk("QoneReadMin", min(q1), 4)

# ------------------------------------------------------------ supplementary pilots: every pilot number from the raw counts
# Uses only the raw count files, the pair list, the exact/noisy kernel arrays, the main-run pair records and the job records;
# no pilot script and no pilot results file is read or imported.
from datetime import datetime, timedelta, timezone
import math
PL1, PL2 = f"{D}/pilot_mitigation", f"{D}/pilot_dd_twirling"
pl_rows = list(csv.reader(open(f"{PL2}/pilot_pairs.csv")))[1:]
pl_ij = [(int(r[0]), int(r[1])) for r in pl_rows]
Kex_pl = np.load(f"{D}/K_train_ideal_scale005.npy")
pl_e = np.array([Kex_pl[i, j] for i, j in pl_ij])
assert np.allclose(pl_e, [float(r[3]) for r in pl_rows], rtol=0, atol=1e-15)
chk("PilNpairs", len(pl_ij), exact=True)


def pl_counts(path):
    return np.array([p["counts"] for p in json.load(open(path))["pubs"]], dtype=float)


def pl_assignment(c1, c2):
    tot = c1 + c2
    return (tot / tot.sum(axis=1, keepdims=True)).T


# readout pilot: replicates A, B, C = pubs 16-215, 216-415, 416-615; assignment sets = pubs 0-15 and 616-631
c1 = pl_counts(f"{PL1}/raw_counts_batch.json")
A1 = pl_assignment(c1[0:16], c1[616:632])
reps1 = [c1[16 + 200 * r:216 + 200 * r] / 1024 for r in range(3)]
raw1 = [np.abs(p[:, 0] - pl_e).mean() for p in reps1]
cor1 = [np.abs(p @ np.linalg.inv(A1)[0] - pl_e).mean() for p in reps1]
chk("PilReadNrep", len(reps1), exact=True)
chk("PilReadRawMAD", np.mean(raw1), 4); chk("PilReadCorrMAD", np.mean(cor1), 4)
chk("PilReadRedPct", round(100 * (np.mean(raw1) - np.mean(cor1)) / np.mean(raw1)), exact=True)

# main run on the same pairs, from the archived pair records (not from the assembled matrix)
pl_main = {}
for r_ in csv.reader(open(f"{HW}/completed_pairs.txt")):
    if r_ and r_[0] == "train_train":
        pl_main[(int(r_[1]), int(r_[2]))] = float(r_[3])
pl_hw = np.array([pl_main[p] for p in pl_ij])
Kns_pl = np.load(f"{D}/K_train_noisy.npy")
pl_ns = np.array([Kns_pl[i, j] for i, j in pl_ij])
s_main = (pl_hw - pl_e).mean()
s_read = np.mean([(p[:, 0] - pl_e).mean() for p in reps1])
chk("PilResidCommon", (pl_hw - pl_ns).mean(), 4)

# DD / twirling pilot
raw2 = {(a, r): pl_counts(f"{PL2}/raw_counts_{a}_r{r}.json") / 1024 for a in ("base", "dd", "tw", "ddtw") for r in (1, 2)}
mad2 = {k: np.abs(v[:, 0] - pl_e).mean() for k, v in raw2.items()}
bm_ = (mad2[("base", 1)] + mad2[("base", 2)]) / 2
chk("PilBaseMAD", bm_, 4)
s_base = np.mean([(raw2[("base", r)][:, 0] - pl_e).mean() for r in (1, 2)])
for arm, nm_ in (("dd", "DDd"), ("tw", "Twd"), ("ddtw", "Bothd")):
    for r, w in ((1, "One"), (2, "Two")):
        chk(f"Pil{nm_}{w}", abs(mad2[(arm, r)] - bm_), 4)
chk("PilScatTw", np.abs(raw2[("tw", 1)][:, 0] - raw2[("tw", 2)][:, 0]).mean(), 4)
chk("PilScatBoth", np.abs(raw2[("ddtw", 1)][:, 0] - raw2[("ddtw", 2)][:, 0]).mean(), 4)


def pl_ref(pv, n=1024):                              # exact two-sample sampling reference: mean over pairs of E|X - Y| / n, X, Y ~ Binomial(n, p)
    k = np.arange(n + 1)
    lg = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k])
    tot = 0.0
    for p in pv:
        pm = np.exp(lg + k * math.log(p) + (n - k) * math.log(1 - p))
        tot += float((np.outer(pm, pm) * np.abs(k[:, None] - k[None, :])).sum()) / n
    return tot / len(pv)


chk("PilScatRef", pl_ref(pl_e), 4)
A2 = pl_assignment(pl_counts(f"{PL2}/raw_counts_am1.json"), pl_counts(f"{PL2}/raw_counts_am2.json"))
cor2 = np.mean([np.abs(raw2_p @ np.linalg.inv(A2)[0] - pl_e).mean() for raw2_p in (raw2[("base", 1)], raw2[("base", 2)])])
chk("PilSessBRedPct", round(100 * (bm_ - cor2) / bm_), exact=True)
pc_on, pc_off = pl_counts(f"{PL2}/raw_counts_pc_ddon.json"), pl_counts(f"{PL2}/raw_counts_pc_ddoff.json")
chk("PilCtrlOn", pc_on[1][1] / pc_on[1].sum(), 2); chk("PilCtrlOff", pc_off[1][1] / pc_off[1].sum(), 2)
sess_ = [s_main, s_read, s_base]
chk("SessMain", s_main, 4); chk("SessRead", s_read, 4); chk("SessBase", s_base, 4); chk("SessRange", max(sess_) - min(sess_), 4)

# job records: job counts from the number of raw-count files, dates, usage and calibration from the job mappings
pl_files = lambda d: sorted(f for f in os.listdir(d) if f.startswith("raw_counts_"))
chk("PilJobsRead", len(pl_files(PL1)), exact=True); chk("PilJobsDD", len(pl_files(PL2)), exact=True)
pl_m1 = json.load(open(f"{PL1}/job_mapping_pilot.json"))["jobs"]; pl_m2 = json.load(open(f"{PL2}/job_mapping_ddtw.json"))["jobs"]
assert len(pl_m1) == len(pl_files(PL1)) and len(pl_m2) == len(pl_files(PL2))
day_ = lambda j: (datetime.strptime(j["timestamps"]["created"][:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc) + timedelta(hours=10)).strftime("%Y-%m-%d")
assert len({day_(j) for j in pl_m1}) == 1 and len({day_(j) for j in pl_m2}) == 1
chk("PilDateRead", day_(pl_m1[0]), exact=True); chk("PilDateDD", day_(pl_m2[0]), exact=True)
chk("PilUsage", sum(int(j["usage_s"]) for j in pl_m1 + pl_m2), exact=True)
assert len({j["calibration_last_update"] for j in pl_m1 + pl_m2}) == 1
chk("PilCalTs", (pl_m1 + pl_m2)[0]["calibration_last_update"][:19], exact=True)
chk("PilCtrlTau", round([j for j in pl_m2 if j["label"] == "pc_ddon"][0]["control_delays_us"][1]), exact=True)

# ------------------------------------------------------------ report
bad = [r for r in results if not r[3]]
print(f"independent recomputation: {len(results)} checks, {len(bad)} mismatches")
for name, got, exp, ok in results:
    print(f"{'OK      ' if ok else 'MISMATCH'} {name:22s} recomputed={got} manuscript={exp}")
sys.exit(1 if bad else 0)
