"""
Step 15 - Generate every number macro, table and figure used by the manuscript from the SAVED outputs/records.

Writes ../manuscript/assets/:
  numbers.tex            \\newcommand macros (each annotated with its source file)
  tab_*.tex              LaTeX tables
  fig*.pdf/.eps/.png     figures (PNG only for quick visual checks)
Numbers in the manuscript text come from numbers.tex and tables from tab_*.tex.
All parsers assert their matches, so a changed output format fails loudly instead of silently dropping a value.
"""
import csv
import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

D = os.path.dirname(os.path.abspath(__file__))
HW = os.path.join(os.path.dirname(D), "hardware")
OUT = os.path.join(os.path.dirname(D), "manuscript", "assets")
os.makedirs(OUT, exist_ok=True)

NUM = {}          # name -> (value string, source)


def put(name, val, src):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in NUM, f"duplicate macro {name}"
    NUM[name] = (str(val), src)


def txt(path):
    return open(path, encoding="utf-8", errors="replace").read()


def one(pattern, text, flags=0):
    m = re.findall(pattern, text, flags)
    assert len(m) >= 1, f"pattern not found: {pattern}"
    return m[0]


# ------------------------------------------------------------------ 01, 02
t = txt(f"{D}/01_load_data_output.txt")
put("Npatients", one(r"Loaded (\d+) patients", t), "01_load_data_output.txt")
put("Ngenes", one(r"patients x (\d+) genes", t), "01_load_data_output.txt")
put("NALL", one(r"ALL\s+(\d+)", t), "01_load_data_output.txt")
put("NAML", one(r"AML\s+(\d+)", t), "01_load_data_output.txt")
t = txt(f"{D}/02_feature_select_output.txt")
ev = [float(x) for x in re.findall(r"[\d.]+", one(r"Explained variance ratio: \[(.*?)\]", t))]
assert len(ev) == 4
for i, v in enumerate(ev):
    put(f"EVR{'ABCD'[i]}", f"{v:.3f}", "02_feature_select_output.txt")
put("EVRcum", one(r"Cumulative: ([\d.]+)", t), "02_feature_select_output.txt")
oor, tot = re.findall(r"outside \[-pi,pi\].*?: (\d+) / (\d+)", t)[0]
put("Noutofrange", oor, "02_feature_select_output.txt"); put("Nangvalues", tot, "02_feature_select_output.txt")
trn, tst = re.findall(r"Train: \((\d+), 4\), Test: \((\d+), 4\)", t)[0]
put("Ntrain", trn, "02_feature_select_output.txt"); put("Ntest", tst, "02_feature_select_output.txt")
a, b, c, d = re.findall(r"label balance: \[(\d+)\s+(\d+)\], Test: \[(\d+)\s+(\d+)\]", t)[0]
put("NtrainALL", a, "02"); put("NtrainAML", b, "02"); put("NtestALL", c, "02"); put("NtestAML", d, "02")

# ------------------------------------------------------------------ 03b / 03 (concentration at full angle range)
t = txt(f"{D}/03b_fix_concentration_output.txt")
m = re.search(r"ZZFeatureMap reps=1 ent=linear\s+offdiag\(mean=([\d.]+) std=([\d.]+) range=\[([\d.]+),([\d.]+)\]\)\s+acc=([\d.]+) f1=([\d.]+)", t)
assert m
put("ConcMean", m.group(1), "03b_fix_concentration_output.txt"); put("ConcStd", m.group(2), "03b"); put("ConcAcc", m.group(5), "03b")
put("ConcFone", m.group(6), "03b")
accs = [float(x) for x in re.findall(r"acc=([\d.]+) f1=", t.split("--- Now sweeping")[0])]
put("ConfigAccMin", f"{min(accs):.3f}", "03b"); put("ConfigAccMax", f"{max(accs):.3f}", "03b"); put("NConfigs", len(accs), "03b")

# ------------------------------------------------------------------ 03c scale sweep
t = txt(f"{D}/03c_scale_sweep_output.txt")
sweep = [(float(a), float(b), float(c), float(d), float(e), float(f)) for a, b, c, d, e, f in re.findall(
    r"scale=([\d.]+)\s+offdiag\(mean=([\d.]+) std=([\d.]+)\)\s+cv_acc=([\d.]+)\s+test_acc=([\d.]+) test_f1=([\d.]+)", t)]
assert len(sweep) == 8, len(sweep)
best = re.search(r"Best scale by CV accuracy: ([\d.]+) \(cv_acc=([\d.]+)", t)
put("BestScale", best.group(1), "03c_scale_sweep_output.txt"); put("BestScaleCV", best.group(2), "03c")
s05 = [r for r in sweep if abs(r[0] - 0.05) < 1e-9][0]
put("ScaleFiveMean", f"{s05[1]:.3f}", "03c"); put("ScaleFiveStd", f"{s05[2]:.3f}", "03c")
s10 = [r for r in sweep if abs(r[0] - 0.10) < 1e-9][0]
put("ScaleTenCV", f"{s10[3]:.3f}", "03c"); put("ScaleTenMean", f"{s10[1]:.3f}", "03c")
put("ScaleMaxCV", f"{max(r[3] for r in sweep):.3f}", "03c"); put("ScaleMinCV", f"{min(r[3] for r in sweep):.3f}", "03c")
with open(f"{OUT}/tab_scale.tex", "w") as f:
    f.write("\\begin{tabular}{@{}rcccc@{}}\n\\toprule\n$s$ & off-diag. mean & off-diag. SD & CV accuracy & test accuracy (F1) \\\\\n\\midrule\n")
    for s, mu, sd, cv, ta, tf in sweep:
        f.write(f"{s:.2f} & {mu:.3f} & {sd:.3f} & {cv:.3f} & {ta:.3f} ({tf:.3f}) \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ 10 three-way comparison
t = txt(f"{D}/10_three_way_comparison_output.txt")
envs = {}
for name, key in [("exact noiseless", "Ex"), ("noisy simulation", "Ns"), ("real hardware", "Hw")]:
    m = re.search(rf"^{name}\s+acc=([\d.]+) \(Wilson 95% CI ([\d.]+)-([\d.]+)\) f1=([\d.]+) confusion\[ALL/AML: TN=(\d+) FP=(\d+) FN=(\d+) TP=(\d+)\]", t, re.M)
    assert m, name
    envs[key] = m.groups()
put("AccAll", envs["Ex"][0], "10_three_way_comparison_output.txt"); put("CIlo", envs["Ex"][1], "10"); put("CIhi", envs["Ex"][2], "10")
put("FoneAll", envs["Ex"][3], "10")
assert all(v == envs["Ex"] for v in envs.values()), "environments differ -- table/text assume identical"
# eigenvalues of the sampled (unprojected) training kernels
for key, fn in [("Hw", "K_train_hardware_full.npy"), ("Ns", "K_train_noisy.npy")]:
    Ks = np.load(f"{D}/{fn}"); ev = np.linalg.eigvalsh((Ks + Ks.T) / 2)
    put(f"NegEig{key}", int((ev < -1e-10).sum()), f"derived: eigenvalues of {fn}"); put(f"MinEig{key}", f"{ev.min():.3f}".replace("-", "$-$"), f"derived: eigenvalues of {fn}")
put("NcorrectAll", int(envs["Ex"][4]) + int(envs["Ex"][7]), "10")
put("TN", envs["Ex"][4], "10"); put("FP", envs["Ex"][5], "10"); put("FN", envs["Ex"][6], "10"); put("TP", envs["Ex"][7], "10")
agree = re.findall(r"identical predictions, .*?: (\d+)/(\d+)", t)
assert len(agree) == 3 and all(a == b for a, b in agree)
put("NagreeAll", agree[0][0], "10")
mis = re.search(r"misclassified test indices: \{'exact noiseless': \[(\d+)\], 'noisy simulation': \[(\d+)\], 'real hardware': \[(\d+)\]\}", t)
assert mis and len(set(mis.groups())) == 1
put("MisIdx", mis.group(1), "10")
ks = {}
for name, key in [("exact noiseless", "Ex"), ("noisy simulation", "Ns"), ("real hardware", "Hw")]:
    m = re.search(rf"^{name}\s+mean=([\d.]+) std=([\d.]+)$", t, re.M)
    assert m, name
    ks[key] = m.groups()
    put(f"Mean{key}", m.group(1), "10"); put(f"Std{key}", m.group(2), "10")
put("Npairs", one(r"n_pairs = (\d+)", t), "10")
dev = {}
for name, key in [("noisy simulation", "Ns"), ("real hardware", "Hw")]:
    m = re.search(rf"^{name}\s+mean\|diff\|=([\d.]+) max\|diff\|=([\d.]+) \| shot-noise-only expected mean\|diff\|=([\d.]+)", t, re.M)
    assert m, name
    dev[key] = m.groups()
    put(f"Dev{key}", m.group(1), "10"); put(f"Max{key}", m.group(2), "10")
put("ShotOnly", dev["Hw"][2], "10"); assert dev["Hw"][2] == dev["Ns"][2]
put("DevRatioHw", f"{float(dev['Hw'][0]) / float(dev['Hw'][2]):.1f}", "derived: DevHw / ShotOnly")
m = re.search(r"hardware vs noisy sim \(both sampled\): mean\|diff\|=([\d.]+) max\|diff\|=([\d.]+) \| shot-noise-only expected mean\|diff\|=([\d.]+)", t)
put("DevHwNs", m.group(1), "10"); put("ShotOnlyTwo", m.group(3), "10")
tm = re.findall(r"^(noisy simulation|real hardware)\s+mean\|diff\|=([\d.]+) max\|diff\|=([\d.]+) \| shot-noise-only expected mean\|diff\|=([\d.]+)", t.split("test block")[1], re.M)
assert len(tm) == 2
put("DevTestNs", tm[0][1], "10"); put("DevTestHw", tm[1][1], "10"); put("ShotOnlyTest", tm[0][3], "10")
m = re.search(r"Paired mean \(hardware - noisy sim\), train off-diag: ([+-][\d.]+)", t); put("PairedHwNs", m.group(1).replace("-", "$-$"), "10")
bias = re.findall(r"^(noisy simulation|real hardware)\s+([+-][\d.]+)$", t, re.M)
assert len(bias) == 2
put("BiasNs", bias[0][1].replace("-", "$-$"), "10"); put("BiasHw", bias[1][1].replace("-", "$-$"), "10")

# ------------------------------------------------------------------ 12 classical baselines (seed-42 split)
t = txt(f"{D}/12_classical_baselines_output.txt")
blocks = re.split(r"=== Feature set: ", t)[1:]
assert len(blocks) == 3
base = {}
for blk in blocks:
    head = blk.split(" ===")[0]
    key = "pca" if head.startswith("4 PCA") else ("top40" if head.startswith("top-40") else "all")
    for mm in re.finditer(r"^(RBF SVM \(defaults\)|RBF SVM \(tuned C,gamma\)|Linear SVM \(tuned C\)|Logistic regression \(tuned C\)|k-NN \(tuned k\)|Random forest \(500 trees\))\s+test acc=([\d.]+) \(Wilson ([\d.]+)-([\d.]+)\) F1=([\d.]+) \[.*?\] misclassified=(\[.*?\]) \| train CV acc=([\d.]+)", blk, re.M):
        base[(key, mm.group(1))] = mm.groups()[1:]
assert len(base) == 18, len(base)
models12 = ["RBF SVM (defaults)", "RBF SVM (tuned C,gamma)", "Linear SVM (tuned C)", "Logistic regression (tuned C)", "k-NN (tuned k)", "Random forest (500 trees)"]
for key in ("pca", "top40"):
    assert all(base[(key, m)][0] == base[("pca", models12[0])][0] and base[(key, m)][4] == "[15]" for m in models12)
put("BaseTieAcc", base[("pca", models12[0])][0], "12_classical_baselines_output.txt")
put("AllGeneMin", min(base[("all", m)][0] for m in models12), "12"); put("AllGeneMax", max(base[("all", m)][0] for m in models12), "12")
name_tex = {"RBF SVM (defaults)": "RBF SVM, defaults", "RBF SVM (tuned C,gamma)": "RBF SVM, tuned $(C,\\gamma)$",
            "Linear SVM (tuned C)": "Linear SVM, tuned $C$", "Logistic regression (tuned C)": "Logistic regression, tuned $C$",
            "k-NN (tuned k)": "$k$-NN, tuned $k$", "Random forest (500 trees)": "Random forest (500 trees)"}
with open(f"{OUT}/tab_baselines.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\nModel & 4 PCA features & top-40 genes & all 7{,}129 genes \\\\\n\\midrule\n")
    for m in models12:
        f.write(f"{name_tex[m]} & {base[('pca', m)][0]} & {base[('top40', m)][0]} & {base[('all', m)][0]} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ 13 split robustness
t = txt(f"{D}/13_split_robustness_output.txt")
rows13 = {}
labels13 = ["Quantum kernel, nested scale choice", "Quantum kernel, fixed scale 0.05 (see header)", "RBF SVM defaults, 4 features",
            "RBF SVM tuned, 4 features", "Logistic regression tuned, top-40 genes", "Random forest, top-40 genes"]
for lab in labels13:
    m = re.search(rf"^{re.escape(lab)}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$", t, re.M)
    assert m, lab
    rows13[lab] = m.groups()
nsplit = int(one(r"across (\d+) stratified", t)); put("Nsplits", nsplit, "13_split_robustness_output.txt")
short13 = {labels13[0]: "Quantum kernel (scale chosen per split)", labels13[1]: "Quantum kernel (fixed $s=0.05$)\\textsuperscript{a}",
           labels13[2]: "RBF SVM, defaults (4 features)", labels13[3]: "RBF SVM, tuned (4 features)",
           labels13[4]: "Logistic regression, tuned (top-40 genes)", labels13[5]: "Random forest (top-40 genes)"}
with open(f"{OUT}/tab_split.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\nModel & mean & SD & median & 2.5\\% & 97.5\\% & min \\\\\n\\midrule\n")
    for lab in labels13:
        v = rows13[lab]
        f.write(f"{short13[lab]} & {v[0]} & {v[1]} & {v[2]} & {v[3]} & {v[4]} & {v[5]} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
put("SplitQmean", rows13[labels13[0]][0], "13"); put("SplitQfixedMean", rows13[labels13[1]][0], "13")
put("SplitQsd", rows13[labels13[0]][1], "13"); put("SplitRBFmean", rows13[labels13[2]][0], "13")
cl = [float(rows13[l][0]) for l in labels13[2:]]
put("SplitClassMin", f"{min(cl):.3f}", "13"); put("SplitClassMax", f"{max(cl):.3f}", "13")
m = re.search(r"Quantum kernel, nested scale choice\s+- RBF SVM defaults, 4 features\s+mean ([+-][\d.]+)\s+quantum better/equal/worse in (\d+)/(\d+)/(\d+) splits", t)
put("PairedNested", m.group(1).replace("-", "$-$"), "13"); put("PairedNestedAbs", f"{abs(float(m.group(1))):.4f}", "13 (absolute value)"); put("PairedNestedSamples", f"{abs(float(m.group(1))) * int(NUM['Ntest'][0]):.1f}", "derived: |paired mean| x Ntest"); put("NestBetter", m.group(2), "13"); put("NestEqual", m.group(3), "13"); put("NestWorse", m.group(4), "13")
m = re.search(r"Quantum kernel, fixed scale 0.05 \(se\s+- RBF SVM defaults, 4 features\s+mean ([+-][\d.]+)\s+quantum better/equal/worse in (\d+)/(\d+)/(\d+) splits", t)
put("PairedFixed", m.group(1).replace("-", "$-$"), "13")
sc = re.search(r"Nested scale choice counts: (\{.*?\})", t).group(1)
counts = {float(k): int(v) for k, v in re.findall(r"([\d.]+): (\d+)", sc)}
put("ScaleChoiceFive", counts[0.05], "13"); put("ScaleChoiceTen", counts[0.1], "13"); put("ScaleChoiceFifteen", counts[0.15], "13"); put("ScaleChoiceTwenty", counts[0.2], "13")
m = re.search(r"Seed-42 fixed-scale accuracy percentile among all splits: (\d+)% strictly lower, (\d+)% equal", t)
put("SeedFortyLower", m.group(1), "13"); put("SeedFortyEqual", m.group(2), "13")

# ------------------------------------------------------------------ 11 / 09 entanglement ablation
t = txt(f"{D}/11_entanglement_ablation_sim_output.txt")
sim = {}
for scale in ("0.05", "0.1"):
    blk = t.split(f"=== scale={scale} ===")[1].split("===")[0]
    ps = [(int(a), float(b), float(c), float(d)) for a, b, c, d in re.findall(r"seed=\s*(\d+)\s+ZZ=([\d.]+)\s+Z=([\d.]+)\s+diff\(ZZ-Z\)=([+-][\d.]+)", blk)]
    assert len(ps) == 5
    summ = re.search(r"entangled better in (\d+)/5 seeds, worse in (\d+)/5, tie (\d+)/5; mean diff ([+-][\d.]+) \(range ([+-][\d.]+) to ([+-][\d.]+)\)", blk)
    st = re.search(r"off-diag mean/std: ZZ ([\d.]+)/([\d.]+)\s+Z ([\d.]+)/([\d.]+)", blk)
    co = re.search(r"off-diag correlation: ZZ-vs-Z ([\d.]+)\s+ZZ-vs-cosine ([\d.]+)\s+Z-vs-cosine ([\d.]+)", blk)
    sim[scale] = {"seeds": ps, "better": summ.group(1), "worse": summ.group(2), "mean": summ.group(4), "lo": summ.group(5), "hi": summ.group(6), "stats": st.groups(), "corr": co.groups()}
t = txt(f"{D}/09_ablation_real_hardware_output.txt")
hw = []
for mm in re.finditer(r"^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([+-][\d.]+)\s+\|\s+([\d.]+)\s+([\d.]+)\s+([+-][\d.]+)\s*$", t, re.M):
    hw.append(tuple(mm.groups()))
assert len(hw) == 5
hsum = re.search(r"hardware: entangled better in (\d+)/5 seeds, worse in (\d+)/5, mean diff=([+-][\d.]+)", t)
isum = re.search(r"ideal   : entangled better in (\d+)/5 seeds, worse in (\d+)/5, mean diff=([+-][\d.]+)", t)
dh = [float(r[3]) for r in hw]
put("HwAblMean", hsum.group(3), "09_ablation_real_hardware_output.txt"); put("HwAblMeanAbs", hsum.group(3).lstrip("+"), "09 (sign removed for prose)"); put("HwAblLo", f"{min(dh):+.4f}", "09"); put("HwAblHi", f"{max(dh):+.4f}", "09")
put("HwAblBetter", hsum.group(1), "09")
put("HwZZcvLo", f"{min(float(r[1]) for r in hw):.3f}", "09"); put("HwZZcvHi", f"{max(float(r[1]) for r in hw):.3f}", "09")
put("HwZcvLo", f"{min(float(r[2]) for r in hw):.3f}", "09"); put("HwZcvHi", f"{max(float(r[2]) for r in hw):.3f}", "09")
put("SimAblFiveMean", sim["0.05"]["mean"], "11_entanglement_ablation_sim_output.txt")
put("SimAblFiveLo", sim["0.05"]["lo"], "11"); put("SimAblFiveHi", sim["0.05"]["hi"], "11"); put("SimAblFiveBetter", sim["0.05"]["better"], "11")
put("SimAblTenMean", sim["0.1"]["mean"].replace("-", "$-$"), "11"); put("SimAblTenLo", sim["0.1"]["lo"].replace("-", "$-$"), "11")
put("SimAblTenHi", sim["0.1"]["hi"].replace("-", "$-$"), "11"); put("SimAblTenWorse", sim["0.1"]["worse"], "11")
put("CorrZZcosFive", sim["0.05"]["corr"][1], "11"); put("CorrZZcosTen", sim["0.1"]["corr"][1], "11")
put("CorrZcosFive", sim["0.05"]["corr"][2], "11"); put("CorrZcosTen", sim["0.1"]["corr"][2], "11")
put("CorrZZZFive", sim["0.05"]["corr"][0], "11"); put("CorrZZZTen", sim["0.1"]["corr"][0], "11")
put("ZkernMeanIdeal", sim["0.05"]["stats"][2], "11"); put("ZkernStdIdeal", sim["0.05"]["stats"][3], "11")
put("SimZTenCV", sorted({f"{r[2]:.3f}" for r in sim["0.1"]["seeds"]})[0], "11")
assert len({f"{r[2]:.3f}" for r in sim["0.1"]["seeds"]}) == 1
put("SimZZTenCVLo", f"{min(r[1] for r in sim['0.1']['seeds']):.3f}", "11"); put("SimZZTenCVHi", f"{max(r[1] for r in sim['0.1']['seeds']):.3f}", "11")
put("SimZZFiveCVLo", f"{min(r[1] for r in sim['0.05']['seeds']):.3f}", "11"); put("SimZZFiveCVHi", f"{max(r[1] for r in sim['0.05']['seeds']):.3f}", "11")
put("SimZFiveCVLo", f"{min(r[2] for r in sim['0.05']['seeds']):.3f}", "11"); put("SimZFiveCVHi", f"{max(r[2] for r in sim['0.05']['seeds']):.3f}", "11")
m = re.search(r"^Z hardware\s+mean=([\d.]+) std=([\d.]+)", t, re.M); put("ZhwMean", m.group(1), "09"); put("ZhwStd", m.group(2), "09")
assert m.group(1) != NUM["MeanHw"][0], "Z-hardware regex matched the ZZ line"
m = re.search(r"Z  hw vs ideal: mean\|diff\|=([\d.]+) max=([\d.]+)", t); put("ZhwDev", m.group(1), "09"); put("ZhwMax", m.group(2), "09")
m = re.search(r"shot-noise-only expected mean\|diff\| vs exact kernel.*?ZZ ([\d.]+)\s+Z ([\d.]+)", t); put("ShotOnlyZ", m.group(2), "09")
put("SampleStep", f"{100 / int(NUM['Ntrain'][0]):.1f}", "derived: 100/Ntrain (one validation sample per 54 train)")
with open(f"{OUT}/tab_ablation.tex", "w") as f:
    f.write("\\begin{tabular}{@{}llcccc@{}}\n\\toprule\nExecution & Scale $s$ & CV acc. ZZ & CV acc. Z & mean difference (range) & ZZ better \\\\\n\\midrule\n")
    for lab, scale in [("Exact simulation", "0.05"), ("Exact simulation", "0.1")]:
        r = sim[scale]
        lo = min(x[1] for x in r["seeds"]); hi = max(x[1] for x in r["seeds"]); zl = min(x[2] for x in r["seeds"]); zh = max(x[2] for x in r["seeds"])
        rng = lambda a, b: f"{a:.3f}" if abs(a - b) < 5e-4 else f"{a:.3f}--{b:.3f}"
        f.write(f"{lab} & {float(scale):.2f} & {rng(lo, hi)} & {rng(zl, zh)} & {r['mean'].replace('-', '$-$')} ({r['lo'].replace('-', '$-$')} to {r['hi'].replace('-', '$-$')}) & {r['better']}/5 \\\\\n")
    f.write(f"Hardware (\\texttt{{ibm\\_marrakesh}}) & 0.05 & {NUM['HwZZcvLo'][0]}--{NUM['HwZZcvHi'][0]} & {NUM['HwZcvLo'][0]}--{NUM['HwZcvHi'][0]} & {hsum.group(3)} ({min(dh):+.4f} to {max(dh):+.4f}) & {hsum.group(1)}/5 \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
with open(f"{OUT}/tab_ablation_seeds.tex", "w") as f:
    f.write("\\begin{tabular}{@{}rcccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Simulation, $s=0.05$} & \\multicolumn{2}{c}{Simulation, $s=0.10$} & \\multicolumn{2}{c}{Hardware, $s=0.05$} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nSeed & ZZ & Z & ZZ & Z & ZZ & Z \\\\\n\\midrule\n")
    hwd = {int(r[0]): r for r in hw}
    for i in range(5):
        s5, s10 = sim["0.05"]["seeds"][i], sim["0.1"]["seeds"][i]
        assert s5[0] == s10[0] == int(hw[i][0])
        f.write(f"{s5[0]} & {s5[1]:.3f} & {s5[2]:.3f} & {s10[1]:.3f} & {s10[2]:.3f} & {float(hw[i][1]):.3f} & {float(hw[i][2]):.3f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ 16 scale-matched ablation
t = txt(f"{D}/16_ablation_scale_matched_output.txt")
smrows = [tuple(float(x) for x in g) for g in re.findall(
    r"^\s*([\d.]+) \|\s+([\d.]+)/([\d.]+)\s+([\d.]+) \|\s+([\d.]+)/([\d.]+)\s+([\d.]+) \|$", t, re.M)]
assert len(smrows) == 8, len(smrows)       # scale, ZZ mean, ZZ sd, ZZ cv, Z mean, Z sd, Z cv
zz_cv = [r[3] for r in smrows]; z_cv = [r[6] for r in smrows]; sm_scales = [r[0] for r in smrows]
put("ZZbestCV", f"{max(zz_cv):.3f}", "16_ablation_scale_matched_output.txt"); put("ZZbestScale", f"{sm_scales[int(np.argmax(zz_cv))]:.2f}", "16")
put("ZbestCV", f"{max(z_cv):.3f}", "16")
z_best_scales = [s for s, c in zip(sm_scales, z_cv) if c >= max(z_cv) - 1e-9]
put("ZbestScaleA", f"{z_best_scales[0]:.2f}", "16"); put("ZbestScaleB", f"{z_best_scales[1]:.2f}", "16"); assert len(z_best_scales) == 2
ge98 = [s for s, c in zip(sm_scales, z_cv) if c >= 0.98]
assert ge98 == sm_scales[1:], ge98
put("ZgeLo", f"{ge98[0]:.2f}", "16"); put("ZgeHi", f"{ge98[-1]:.2f}", "16"); put("ZgeCount", len(ge98), "16")
put("ZZgeCount", sum(c >= 0.98 for c in zz_cv), "16"); assert sum(c >= 0.98 for c in zz_cv) == 1
put("ZZCVsweepTen", f"{zz_cv[1]:.3f}", "16"); put("ZCVsweepFive", f"{z_cv[0]:.3f}", "16"); put("ZZCVsweepFive", f"{zz_cv[0]:.3f}", "16")
put("ZmeanTen", f"{smrows[1][4]:.3f}", "16"); put("ZsdTen", f"{smrows[1][5]:.3f}", "16")
with open(f"{OUT}/tab_scale_matched.tex", "w") as f:
    f.write("\\begin{tabular}{@{}rcccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{ZZ (entangled)} & \\multicolumn{3}{c}{Z (product state)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n$s$ & mean & SD & CV acc. & mean & SD & CV acc. \\\\\n\\midrule\n")
    for r in smrows:
        f.write(f"{r[0]:.2f} & {r[1]:.3f} & {r[2]:.3f} & {r[3]:.3f} & {r[4]:.3f} & {r[5]:.3f} & {r[6]:.3f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ job inventory, circuits, usage
t = txt(f"{HW}/job_usage_audit_output.txt")
jobs = re.findall(r"^(\w{20}) (personal|default-ibm-cloud)\s+(?:JobStatus\.)?DONE\s+backend=(\S+) created=(\S+ \S+) pubs=\s*(\d+) \(mapping\s+\d+\) default_shots=(\d+) stored_counts=(\d+) usage_s=(\d+) tags=\['(.*?)'\]", t, re.M)
assert len(jobs) == 15, len(jobs)
assert all(j[2] == "ibm_marrakesh" and j[5] == "1024" and j[6] == "1024" for j in jobs)
put("Njobs", len(jobs), "hardware/job_usage_audit_output.txt")
tot = re.findall(r"TOTAL (.*?): jobs=(\d+) pubs=(\d+) usage_s=(\d+)", t)
assert len(tot) == 2
put("NcircMain", tot[0][2], "hardware/job_usage_audit_output.txt"); put("UsageMain", tot[0][3], "job audit"); put("NjobsMain", tot[0][1], "job audit")
put("NcircAbl", tot[1][2], "job audit"); put("UsageAbl", tot[1][3], "job audit"); put("NjobsAbl", tot[1][1], "job audit")
put("NcircTotal", int(tot[0][2]) + int(tot[1][2]), "derived"); put("UsageTotal", int(tot[0][3]) + int(tot[1][3]), "derived")
put("Shots", "1024", "job audit (all 15 jobs: default_shots=1024, stored counts=1024)")
with open(f"{OUT}/tab_jobs.tex", "w") as f:
    f.write("\\small\n\\begin{tabular}{@{}rllrrl@{}}\n\\toprule\n\\# & Job ID & Kernel & Circuits & QPU s & Started (UTC+10)\\\\\n\\midrule\n")
    for i, j in enumerate(jobs):
        kern = "ZZ" if i < 11 else "Z"
        f.write(f"{i + 1} & \\texttt{{{j[0]}}} & {kern} & {j[4]} & {j[7]} & {j[3]} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ calibration regimes + bias
t = txt(f"{HW}/calibration_regimes_audit_output.txt")
nreg_main = int(one(r"main-matrix regimes: (\d+)", t)); nreg_abl = int(one(r"ablation regimes: (\d+)", t))
put("NregMain", nreg_main, "hardware/calibration_regimes_audit_output.txt"); put("NregAbl", nreg_abl, "calibration audit")
nreg_total = int(one(r"TOTAL distinct calibration timestamps: (\d+)", t))
assert nreg_total == nreg_main + nreg_abl
put("NregTotal", nreg_total, "hardware/calibration_regimes_audit_output.txt")
t14 = txt(f"{D}/14_batch_bias_audit_output.txt")
reg = re.findall(r"^(ZZ|Z)\s+(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\+10:00: jobs=(\d+) circuits=(\d+) q1 readout error=([\d.]+) mean\(hw-exact\)=([+-][\d.]+) mean\|dev\|=([\d.]+) shot-only=([\d.]+)", t14, re.M)
assert len(reg) == 8, len(reg)
zzb = [float(r[5]) for r in reg if r[0] == "ZZ"]; zb = [float(r[5]) for r in reg if r[0] == "Z"]
put("BiasZZlo", f"{min(zzb):.3f}".replace("-", "$-$"), "14_batch_bias_audit_output.txt"); put("BiasZZhi", f"{max(zzb):.3f}".replace("-", "$-$"), "14")
put("BiasZlo", f"{min(zb):.3f}".replace("-", "$-$"), "14"); put("BiasZhi", f"{max(zb):.3f}".replace("-", "$-$"), "14")
big = [float(r[5]) for r in reg if r[0] == "ZZ" and int(r[3]) >= 100]
put("BiasZZbigLo", f"{min(big):.3f}".replace("-", "$-$"), "14"); put("BiasZZbigHi", f"{max(big):.3f}".replace("-", "$-$"), "14")
put("QoneReadMax", max(r[4] for r in reg), "14 (calibration_regimes_audit)"); put("QoneReadMin", min(r[4] for r in reg), "14")
with open(f"{OUT}/tab_regimes.tex", "w") as f:
    f.write("\\begin{tabular}{@{}llrrcc@{}}\n\\toprule\nKernel & Calibration timestamp (UTC+10) & Jobs & Circuits & Qubit-1 readout err. & mean(hw$-$exact) \\\\\n\\midrule\n")
    for r in reg:
        f.write(f"{r[0]} & {r[1]} & {r[2]} & {r[3]} & {r[4]} & {r[5].replace('-', '$-$')} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
# calibration table for qubits 0-3 (one representative record per distinct timestamp)
cj = json.load(open(f"{HW}/calibration/calibration_in_effect_per_job.json"))
seen = {}
for r in cj:
    seen.setdefault(r["calibration_last_update"], r)
with open(f"{OUT}/tab_calibration.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nCalibration timestamp & Qubit & $T_1$ ($\\mu$s) & $T_2$ ($\\mu$s) & readout err.\\\\\n\\midrule\n")
    for ts, r in seen.items():
        for q in "0123":
            v = r["qubits"][q]
            f.write(f"{ts.replace('+10:00', '') if q == '0' else ''} & {q} & {v['t1_us']:.0f} & {v['t2_us']:.0f} & {v['readout_error']:.4f} \\\\\n")
        f.write("\\addlinespace\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ circuit resources
t = txt(f"{HW}/circuit_resources_audit_output.txt")
m = re.search(r"ZZFeatureMap\(reps=1, linear\): ops=\{'p': (\d+), 'cx': (\d+), 'h': (\d+)\} depth=(\d+)", t)
put("LogicalCX", m.group(2), "hardware/circuit_resources_audit_output.txt"); put("LogicalDepthZZ", m.group(4), "circuit audit")
m = re.search(r"ZFeatureMap\(reps=1\): ops=.*? depth=(\d+)", t); put("LogicalDepthZ", m.group(1), "circuit audit")
zz = re.search(r"depth min/mean/max = (\d+)/[\d.]+/(\d+); two-qubit gates min/mean/max = (\d+)/[\d.]+/(\d+); non-measure ops min/mean/max = (\d+)/[\d.]+/(\d+)", t)
assert zz.group(1) == zz.group(2) and zz.group(3) == zz.group(4)
put("CompDepthZZ", zz.group(1), "circuit audit"); put("CompCZ", zz.group(3), "circuit audit"); put("CompOpsZZ", zz.group(5), "circuit audit")
allm = re.findall(r"depth min/mean/max = (\d+)/[\d.]+/(\d+); two-qubit gates min/mean/max = (\d+)/[\d.]+/(\d+); non-measure ops min/mean/max = (\d+)/[\d.]+/(\d+)", t)
zl = allm[-1]
put("CompDepthZ", zl[0], "circuit audit"); put("CompTwoQZ", zl[2], "circuit audit"); put("CompOpsZ", zl[4], "circuit audit")

# ------------------------------------------------------------------ environment
t = txt(f"{D}/ENVIRONMENT.txt")
for key, pkg in [("VerQiskit", "qiskit"), ("VerAer", "qiskit-aer"), ("VerRuntime", "qiskit-ibm-runtime"), ("VerQML", "qiskit-machine-learning"), ("VerSklearn", "scikit-learn")]:
    put(key, one(rf"^{pkg}==([\d.]+)$", t, re.M), "ENVIRONMENT.txt")
put("VerPython", one(r"^python ([\d.]+)", t, re.M), "ENVIRONMENT.txt")
nm = json.load(open(f"{HW}/calibration/noise_model_04_2026-10-03_meta.json"))
put("NoisyCalDate", nm["calibration_last_update"].replace("+10:00", ""), "hardware/calibration/noise_model_04_2026-10-03_meta.json")
put("SimSeed", "12345", "04_noisy_sim.py (SIM_SEED)")

# ------------------------------------------------------------------ supplementary pilots (pilot_mitigation/, pilot_dd_twirling/)
from datetime import datetime, timedelta
P1, P2 = f"{D}/pilot_mitigation", f"{D}/pilot_dd_twirling"
SRC1, SRC2 = "pilot_mitigation/pilot_results.json", "pilot_dd_twirling/pilot_ddtw_results.json"
r1, r2 = json.load(open(f"{P1}/pilot_results.json")), json.load(open(f"{P2}/pilot_ddtw_results.json"))
j1, j2 = json.load(open(f"{P1}/job_mapping_pilot.json"))["jobs"], json.load(open(f"{P2}/job_mapping_ddtw.json"))["jobs"]
pil_pairs = list(csv.DictReader(open(f"{P2}/pilot_pairs.csv")))
assert open(f"{P1}/pilot_pairs.csv", "rb").read() == open(f"{P2}/pilot_pairs.csv", "rb").read()
put("PilNpairs", len(pil_pairs), "pilot_dd_twirling/pilot_pairs.csv")


def job_day(job):                                   # day of creation in UTC+10, as elsewhere in the manuscript
    return (datetime.fromisoformat(job["timestamps"]["created"].replace("Z", "+00:00")) + timedelta(hours=10)).strftime("%Y-%m-%d")


for name, jobs, src in (("Read", j1, "pilot_mitigation/job_mapping_pilot.json"), ("DD", j2, "pilot_dd_twirling/job_mapping_ddtw.json")):
    days = {job_day(j) for j in jobs}
    assert len(days) == 1 and all(j["status"] == "DONE" for j in jobs), (name, days)
    put(f"PilJobs{name}", len(jobs), src); put(f"PilDate{name}", days.pop(), src)
put("PilUsage", sum(j["usage_s"] for j in j1 + j2), "pilot_*/job_mapping_*.json (usage_s)")
cal_ts = {j["calibration_last_update"] for j in j1 + j2}
assert len(cal_ts) == 1
put("PilCalTs", cal_ts.pop().replace("+10:00", ""), "pilot_*/job_mapping_*.json (calibration_last_update)")

pr = r1["per_replicate"]
put("PilReadNrep", len(pr), SRC1)
raw1, cor1 = np.mean([pr[k]["raw_MAD"] for k in "ABC"]), np.mean([pr[k]["corr_MAD"] for k in "ABC"])
put("PilReadRawMAD", f"{raw1:.4f}", SRC1); put("PilReadCorrMAD", f"{cor1:.4f}", SRC1)
put("PilReadRedPct", f"{round(100 * (raw1 - cor1) / raw1)}", SRC1)
bm = np.mean(r2["per_arm"]["base"]["MAD"])
put("PilBaseMAD", f"{bm:.4f}", SRC2)
put("PilSessBRedPct", f"{round(100 * (bm - np.mean(r2['overlay']['corrected']['base']['MAD'])) / bm)}", SRC2 + " (overlay)")
for arm, nm_ in (("dd", "DDd"), ("tw", "Twd"), ("ddtw", "Bothd")):
    for i, w in enumerate(("One", "Two")):
        d = r2["per_arm"][arm]["MAD"][i] - bm
        assert (d < 0) if (arm == "ddtw" and i == 1) else (d > 0), (arm, i, d)       # wording: 'raised' except both-options replicate 2 ('lowered')
        put(f"Pil{nm_}{w}", f"{abs(d):.4f}", SRC2)
put("PilScatTw", f"{r2['scatter']['tw']['entrywise']:.4f}", SRC2); put("PilScatBoth", f"{r2['scatter']['ddtw']['entrywise']:.4f}", SRC2)
put("PilScatRef", f"{r2['scatter']['reference']:.4f}", SRC2)
ctrl = {}
for k in ("ddon", "ddoff"):
    pubs = json.load(open(f"{P2}/raw_counts_pc_{k}.json"))["pubs"]
    ctrl[k] = pubs[1]["counts"][1] / pubs[1]["shots"]                   # probability of outcome 1 at the second delay
tau = [j for j in j2 if j["label"] == "pc_ddon"][0]["control_delays_us"][1]
put("PilCtrlTau", f"{tau:.0f}", "pilot_dd_twirling/job_mapping_ddtw.json (control_delays_us)")
put("PilCtrlOn", f"{ctrl['ddon']:.2f}", "pilot_dd_twirling/raw_counts_pc_ddon.json"); put("PilCtrlOff", f"{ctrl['ddoff']:.2f}", "pilot_dd_twirling/raw_counts_pc_ddoff.json")
# mean signed deviation on the common 200 pairs in three sessions
ij = [(int(p["i"]), int(p["j"])) for p in pil_pairs]
Kex_, Kns_, Khw_ = (np.load(f"{D}/{n}.npy") for n in ("K_train_ideal_scale005", "K_train_noisy", "K_train_hardware_full"))
ex_ = np.array([Kex_[i, j] for i, j in ij]); ns_ = np.array([Kns_[i, j] for i, j in ij]); hw_ = np.array([Khw_[i, j] for i, j in ij])
sess = {"Main": float((hw_ - ex_).mean()), "Read": float(np.mean([pr[k]["raw_signed"] for k in "ABC"])), "Base": float(np.mean(r2["per_arm"]["base"]["signed"]))}
assert abs(sess["Main"] - r1["main_run_same_pairs"]["signed"]) < 1e-12
for k, v in sess.items():
    put(f"Sess{k}", f"$-${abs(v):.4f}", SRC1 if k != "Base" else SRC2)
put("SessRange", f"{max(sess.values()) - min(sess.values()):.4f}", f"{SRC1}, {SRC2}")
put("PilResidCommon", f"$-${abs(float((hw_ - ns_).mean())):.4f}", "K_train_hardware_full.npy, K_train_noisy.npy, pilot_pairs.csv")
assert float((hw_ - ns_).mean()) < 0

# ------------------------------------------------------------------ write numbers.tex
with open(f"{OUT}/numbers.tex", "w", encoding="utf-8") as f:
    f.write("% AUTO-GENERATED by main_reproduction/15_paper_assets.py -- do not edit by hand.\n")
    for k, (v, src) in NUM.items():
        f.write(f"\\newcommand{{\\Num{k}}}{{{v}}} % {src}\n")
print(f"numbers.tex: {len(NUM)} macros")

# ================================================================== FIGURES
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
                     "axes.linewidth": 0.6, "ps.fonttype": 42, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
MM = 1 / 25.4
W1, W2 = 119 * MM, 174 * MM
GREY, DARK, MID = "#222222", "#555555", "#999999"
# Colour-blind-safe palette (Okabe-Ito). Every distinction is also carried by marker shape, fill or line style, so the figures stay readable in black and white.
BLUE, VERM, GREEN, SKY, TINT_BLUE, TINT_VERM = "#0072B2", "#D55E00", "#009E73", "#56B4E9", "#dcebf5", "#f8e3d6"


def save(fig, name):
    for ext in ("pdf", "eps", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


# ---- Fig 1: pipeline schematic (two rows, left to right; all boxes inside the axes)
fig, ax = plt.subplots(figsize=(W2, 61 * MM))
ax.set_xlim(0, 100); ax.set_ylim(3, 50); ax.axis("off")
def box(x, y, w, h, s, fc="white"):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=GREY, lw=0.7))
    ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=7, linespacing=1.3)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=GREY, shrinkA=0, shrinkB=0))
# row 1: data and features
R1, H1 = 32, 16
box(1, R1, 20, H1, f"Expression data\n{NUM['Npatients'][0]} patients,\n{int(NUM['Ngenes'][0])} genes")
box(27, R1, 20, H1, f"Stratified split\ntrain {NUM['Ntrain'][0]} / test {NUM['Ntest'][0]}")
box(53, R1, 20, H1, "Training partition only:\nWelch $t$ top-40 genes,\nstandardize,\nPCA (4 components)", fc=TINT_BLUE)
box(79, R1, 20, H1, "Angle map to $[-\\pi,\\pi]$,\nscale by $s$\n(5-fold CV)")
arrow(21, R1 + H1 / 2, 27, R1 + H1 / 2); arrow(47, R1 + H1 / 2, 53, R1 + H1 / 2); arrow(73, R1 + H1 / 2, 79, R1 + H1 / 2)
# connector from the end of row 1 to the start of row 2
ax.plot([89, 89, 14], [R1, 29, 29], color=GREY, lw=0.7, solid_capstyle="butt")
arrow(14, 29, 14, 26)
# row 2: kernel, execution, evaluation
box(1, 5, 26, 21, "Kernel circuit\n$U^{\\dagger}(x')\\,U(x)|0\\rangle$\n$k(x,x')=P(0\\ldots0)$")
box(33, 5, 36, 21, "Execution\n\nexact statevector\nnoisy simulation (Aer, 1024 shots)\nIBM hardware (1024 shots)", fc=TINT_VERM)
box(76, 15, 23, 11, "Precomputed-kernel\nSVM: test metrics,\nablation")
box(76, 5, 23, 7, "Classical models\n(same split)")
arrow(27, 15.5, 33, 15.5); arrow(69, 20.5, 76, 20.5); arrow(87.5, 12, 87.5, 15)
save(fig, "fig1_pipeline")

# ---- Fig 2: scale sweep
fig, axs = plt.subplots(1, 2, figsize=(W2, 55 * MM))
sc = [r[0] for r in sweep]
axs[0].errorbar(sc, [r[1] for r in sweep], yerr=[r[2] for r in sweep], fmt="o-", color=GREEN, ms=3.5, lw=0.8, capsize=2, label="off-diagonal mean $\\pm$ SD")
axs[0].set_xlabel("angle scale $s$"); axs[0].set_ylabel("kernel value"); axs[0].legend(frameon=False, loc="upper right")
axs[1].plot(sc, [r[3] for r in sweep], "s-", color=BLUE, ms=3.5, lw=0.8, label="5-fold CV accuracy (training set)")
axs[1].plot(sc, [r[4] for r in sweep], "^--", color=VERM, ms=3.5, lw=0.8, label="test accuracy")
axs[1].axvline(float(NUM["BestScale"][0]), color=MID, lw=0.6, ls=":")
axs[1].set_xlabel("angle scale $s$"); axs[1].set_ylabel("accuracy"); axs[1].set_ylim(0.55, 1.03); axs[1].legend(frameon=False, loc="lower left")
for a, lab in zip(axs, "ab"): a.text(-0.16, 1.02, f"({lab})", transform=a.transAxes, fontweight="bold")
fig.tight_layout(); save(fig, "fig2_scale_sweep")

# ---- Fig 3: split sensitivity
rows = list(csv.DictReader(open(f"{D}/13_split_robustness_rows.csv")))
assert len(rows) == nsplit
col = lambda k: np.array([float(r[k]) for r in rows])
series = [("q_nested_acc", "Quantum\n(nested $s$)"), ("q_fixed_acc", "Quantum\n($s$=0.05)"), ("rbf_default_acc", "RBF SVM\ndefaults"),
          ("rbf_tuned_acc", "RBF SVM\ntuned"), ("logreg_top40_acc", "Logistic\nreg., top-40"), ("rf_top40_acc", "Random\nforest, top-40")]
fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), gridspec_kw={"width_ratios": [1.5, 1]})
rng = np.random.default_rng(0)
for i, (k, lab) in enumerate(series):
    v = col(k)
    axs[0].scatter(i + rng.uniform(-0.18, 0.18, len(v)), v + rng.uniform(-0.004, 0.004, len(v)), s=5, color=VERM if i > 1 else BLUE, alpha=0.6, lw=0)
    axs[0].hlines(v.mean(), i - 0.32, i + 0.32, color="black", lw=1.4)
axs[0].set_xticks(range(len(series))); axs[0].set_xticklabels([s[1] for s in series], fontsize=6.5)
axs[0].set_ylabel("test accuracy")
d = col("q_nested_acc") - col("rbf_default_acc")
vals = np.round(d * 18).astype(int)
ks = np.arange(vals.min(), vals.max() + 1)
axs[1].bar(ks, [(vals == k).sum() for k in ks], color=BLUE, edgecolor=GREY, lw=0.6)
axs[1].set_xlabel("quantum $-$ RBF SVM, test samples correct"); axs[1].set_ylabel("number of splits")
for a, lab in zip(axs, "ab"): a.text(-0.16, 1.02, f"({lab})", transform=a.transAxes, fontweight="bold")
fig.tight_layout(); save(fig, "fig3_split_sensitivity")

# ---- Fig 4: kernel comparison
Kex, Kns, Khw = np.load(f"{D}/K_train_ideal_scale005.npy"), np.load(f"{D}/K_train_noisy.npy"), np.load(f"{D}/K_train_hardware_full.npy")
off = ~np.eye(len(Kex), dtype=bool)
fig = plt.figure(figsize=(W2, 105 * MM))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.05], hspace=0.42, wspace=0.9)   # heatmaps span 2 columns each; (d) and (e) span 3 each (equal width)
for j, (K, lab) in enumerate([(Kex, "exact"), (Kns, "noisy simulation"), (Khw, "hardware")]):
    ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2]); im = ax.imshow(K, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
    ax.set_title(lab, fontsize=7.5); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.5)
    ax.text(-0.08, 1.12, f"({'abc'[j]})", transform=ax.transAxes, fontweight="bold")
cax = fig.add_axes([0.915, 0.58, 0.012, 0.3]); fig.colorbar(im, cax=cax).set_label("$k(x,x')$", fontsize=7)
ax = fig.add_subplot(gs[1, 0:3])
ax.scatter(Kex[off], Khw[off], s=1.5, color=VERM, alpha=0.4, lw=0, label="hardware"); ax.scatter(Kex[off], Kns[off], s=1.5, color=SKY, alpha=0.5, lw=0, label="noisy sim.")
ax.plot([0, 1], [0, 1], color="black", lw=0.6); ax.set_xlabel("exact kernel value"); ax.set_ylabel("sampled kernel value")
leg = ax.legend(frameon=False, markerscale=5, fontsize=6.5, loc="upper left")
for h in leg.legend_handles: h.set_alpha(1)
ax.text(-0.3, 1.04, "(d)", transform=ax.transAxes, fontweight="bold")
ax = fig.add_subplot(gs[1, 3:6])
bins = np.linspace(-0.12, 0.08, 60)
rs = np.random.default_rng(1)
pe = Kex[off]
shot = rs.binomial(1024, pe) / 1024 - pe
def outline(vals, **kw):   # step outline without the zero-density tails along the baseline
    h, e = np.histogram(vals, bins=bins, density=True)
    nz = np.flatnonzero(h > 0); hh = h.astype(float); hh[:nz[0]] = np.nan; hh[nz[-1] + 1:] = np.nan   # blank only the empty tails
    ax.stairs(hh, e, **kw)
outline(shot, color="black", lw=1.0, label="shot noise only (simulated draws)")
outline((Kns - Kex)[off], color=SKY, lw=1.5, ls="--", label="noisy simulation $-$ exact")
ax.hist((Khw - Kex)[off], bins=bins, histtype="stepfilled", color=VERM, alpha=0.4, lw=0, label="hardware $-$ exact", density=True)
ax.set_xlabel("deviation from exact kernel (off-diagonal entries)"); ax.set_ylabel("density"); ax.legend(frameon=False, fontsize=6.5, loc="upper left")
ax.set_ylim(0, 48); ax.set_xlim(-0.105, 0.06)   # headroom for the legend above the shot-noise peak
ax.text(-0.1, 1.04, "(e)", transform=ax.transAxes, fontweight="bold")
save(fig, "fig4_kernel_comparison")

# ---- Fig 5: ablation (paired dot plots + scale-matched sweep)
fig, axs = plt.subplots(2, 2, figsize=(W2, 105 * MM))
panels = [("Simulation, $s=0.05$", [(r[1], r[2]) for r in sim["0.05"]["seeds"]]), ("Simulation, $s=0.10$", [(r[1], r[2]) for r in sim["0.1"]["seeds"]]),
          ("Hardware, $s=0.05$", [(float(r[1]), float(r[2])) for r in hw])]
for ax, (title, pairs) in zip([axs[0, 0], axs[0, 1], axs[1, 0]], panels):
    for a, b in pairs:
        ax.plot([0, 1], [a, b], color=MID, lw=0.8, zorder=1)
    ax.scatter([0] * len(pairs), [p[0] for p in pairs], s=16, color=BLUE, marker="o", zorder=2)
    ax.scatter([1] * len(pairs), [p[1] for p in pairs], s=16, color="white", edgecolor=VERM, linewidths=1.2, marker="s", zorder=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["ZZ (entangled)", "Z (product)"]); ax.set_xlim(-0.4, 1.4); ax.set_title(title, fontsize=7.5)
    ax.set_ylim(0.68, 1.03); ax.set_ylabel("5-fold CV accuracy")
ax = axs[1, 1]
ax.plot(sm_scales, zz_cv, "o-", color=BLUE, ms=3.5, lw=0.9, label="ZZ (entangled)")
ax.plot(sm_scales, z_cv, "s--", color=VERM, mfc="white", ms=3.5, lw=0.9, label="Z (product state)")
ax.set_xlabel("angle scale $s$"); ax.set_ylabel("CV accuracy (mean of 5 seeds)"); ax.set_ylim(0.55, 1.03); ax.legend(frameon=False, loc="lower left")
ax.set_title("Simulation, each map at every scale", fontsize=7.5)
for a, lab in zip([axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]], "abcd"): a.text(-0.2, 1.06, f"({lab})", transform=a.transAxes, fontweight="bold")
fig.tight_layout(); save(fig, "fig5_ablation")
print("figures written:", sorted(f for f in os.listdir(OUT) if f.endswith('.pdf')))
