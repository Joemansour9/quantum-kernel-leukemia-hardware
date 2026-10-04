"""
Step 18 - Fit/eval leakage verification for the script the Methods section describes (02_feature_select.py).

1. Re-run the CURRENT 02_feature_select.py in a scratch copy and diff stdout and every saved array against the files in
   this folder (bit-for-bit).
2. Perturbation test (expression): overwrite the expression values of the TEST patients with random numbers, re-run 02,
   and require that X_train, y_train, y_test and top_genes are bit-identical to the unperturbed run while X_test changes.
3. Positive control: perturb the expression of ONE TRAINING patient; X_train (and the gene list or PCA) must change,
   proving the test in (2) would have detected leakage.
4. Perturbation test (labels): flip the labels of the test patients AFTER the split, in the function that replicates
   02's pipeline (pipeline_utils.build_features), and require identical training-side features and gene list.
   (The labels cannot be flipped before the split in the script, because the stratified split depends on them.)
"""
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
import pipeline_utils as U

D = U.D
ok_all = True


def run02(workdir):
    r = subprocess.run([sys.executable, "02_feature_select.py"], cwd=workdir, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def load(workdir):
    return {k: np.load(f"{workdir}/{k}.npy") for k in ("X_train", "X_test", "y_train", "y_test")} | {
        "genes": open(f"{workdir}/top_genes.txt").read()}


def prep(base):
    os.makedirs(base)
    for f in ("02_feature_select.py", "expression_log.csv", "labels.csv"):
        shutil.copy(f"{D}/{f}", f"{base}/{f}")


tmp = tempfile.mkdtemp()
# ---- 1. rerun and diff
w1 = f"{tmp}/rerun"; prep(w1)
out1 = run02(w1)
saved = open(f"{D}/02_feature_select_output.txt", encoding="utf-8", errors="replace").read().replace("\r", "")
same_stdout = out1.replace("\r", "").strip() == saved.strip()
a, b = load(w1), {k: np.load(f"{D}/{k}.npy") for k in ("X_train", "X_test", "y_train", "y_test")} | {"genes": open(f"{D}/top_genes.txt").read()}
same_arrays = all(np.array_equal(a[k], b[k]) for k in ("X_train", "X_test", "y_train", "y_test")) and a["genes"] == b["genes"]
print(f"[1] rerun of current 02_feature_select.py: stdout identical to saved output = {same_stdout}; "
      f"X_train/X_test/y_train/y_test/top_genes bit-identical to saved files = {same_arrays}")
ok_all &= same_stdout and same_arrays

# ---- 2. perturb test-patient expression (raw text edit: every other CSV line stays byte-identical;
#         re-saving the file through pandas alone changes training values at the 1e-14 level, which would mask the test)
X, ybin = U.load_expression()
itr, ite = U.split_indices(ybin, 42)
rng = np.random.default_rng(0)


def perturb_lines(base, rows):
    NL = chr(10)
    lines = open(f"{base}/expression_log.csv", encoding="utf-8", newline="").read().split(NL)
    hdr, body = lines[0], lines[1:]
    ncol = body[0].count(",")
    for r in rows:
        key = body[r].split(",", 1)[0]
        body[r] = key + "," + ",".join(repr(float(v)) for v in rng.uniform(0.0, 4.0, size=ncol))
    open(f"{base}/expression_log.csv", "w", encoding="utf-8", newline="").write(NL.join([hdr] + body))


w2 = f"{tmp}/perturb_test"; prep(w2)
perturb_lines(w2, ite)
run02(w2); p = load(w2)
train_same = np.array_equal(p["X_train"], a["X_train"]) and np.array_equal(p["y_train"], a["y_train"]) and np.array_equal(p["y_test"], a["y_test"]) and p["genes"] == a["genes"]
test_changed = not np.allclose(p["X_test"], a["X_test"])
print(f"[2] TEST patients' expression replaced by random values (raw text edit): training features/labels/gene list bit-identical = {train_same}; X_test changed = {test_changed}")
ok_all &= train_same and test_changed

# ---- 3. positive control: perturb one TRAINING patient
w3 = f"{tmp}/perturb_train"; prep(w3)
perturb_lines(w3, [int(itr[0])])
run02(w3); q = load(w3)
detected = not np.array_equal(q["X_train"], a["X_train"])
print(f"[3] positive control (one TRAINING patient perturbed): training features changed = {detected}")
ok_all &= detected

# ---- 4. flip test labels after the split, in the replica pipeline
F0 = U.build_features(X, ybin, itr, ite)
y_flip = ybin.copy(); y_flip[ite] = 1 - y_flip[ite]
F1 = U.build_features(X, y_flip, itr, ite)
same4 = all(np.array_equal(F0[k], F1[k]) for k in ("angles_train", "angles_test", "top40_train", "top40_test")) and F0["top_genes"] == F1["top_genes"]
print(f"[4] TEST labels flipped after the split: all features and the gene list identical = {same4}")
ok_all &= same4
# replica equals the script's saved arrays
rep_ok = np.allclose(F0["angles_train"], b["X_train"], atol=1e-9) and np.allclose(F0["angles_test"], b["X_test"], atol=1e-9)
print(f"[4b] replica pipeline reproduces the saved X_train/X_test = {rep_ok}")
ok_all &= rep_ok
shutil.rmtree(tmp, ignore_errors=True)
print("\nLEAKAGE CHECK:", "PASSED" if ok_all else "FAILED")
sys.exit(0 if ok_all else 1)
