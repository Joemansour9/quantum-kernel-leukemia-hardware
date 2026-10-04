"""
Step 10 - Three-way comparison (exact noiseless / noisy simulation / real
hardware) at the final configuration: ZZFeatureMap(reps=1, linear), angle
scale from chosen_angle_scale.txt, 54 train / 18 test, 1024 shots for both the
noisy simulation (SamplerV2 default, verified) and the hardware runs.

Regenerates the exact noiseless kernel and asserts it matches the saved
K_train_ideal_scale005.npy; reads the saved noisy-simulation and hardware
kernels; reports test metrics, prediction agreement, and kernel-level
deviations against a pair-specific shot-noise expectation.

Shot-noise expectation: each hardware/noisy kernel entry is a binomial
estimate of its true value over 1024 shots, so against the EXACT noiseless
kernel the per-entry sampling SD is sqrt(p(1-p)/1024) (no sqrt(2) -- only one
side is sampled). Between two sampled kernels (noisy vs hardware) it is
sqrt(2) times that. For a zero-mean Gaussian error with SD s, E|error| =
s*sqrt(2/pi); the table reports the mean of that over the off-diagonal
entries, using the exact kernel for p.
"""
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

D = os.path.dirname(os.path.abspath(__file__))
SHOTS = 1024
SCALE = float(open(f"{D}/chosen_angle_scale.txt").read().strip())
Xtr = np.load(f"{D}/X_train.npy") * SCALE
Xte = np.load(f"{D}/X_test.npy") * SCALE
ytr, yte = np.load(f"{D}/y_train.npy"), np.load(f"{D}/y_test.npy")

fmap = ZZFeatureMap(feature_dimension=Xtr.shape[1], reps=1, entanglement="linear")
qk = FidelityQuantumKernel(feature_map=fmap)
K_ideal_tr = qk.evaluate(x_vec=Xtr)
K_ideal_te = qk.evaluate(x_vec=Xte, y_vec=Xtr)
saved = np.load(f"{D}/K_train_ideal_scale005.npy")
print(f"angle scale = {SCALE}; regenerated exact kernel vs saved K_train_ideal_scale005.npy: "
      f"max|diff| = {np.abs(K_ideal_tr - saved).max():.2e}")
assert np.allclose(K_ideal_tr, saved, atol=1e-9)
np.save(f"{D}/K_test_ideal_scale005.npy", K_ideal_te)

K = {
    "exact noiseless": (K_ideal_tr, K_ideal_te),
    "noisy simulation": (np.load(f"{D}/K_train_noisy.npy"), np.load(f"{D}/K_test_noisy.npy")),
    "real hardware": (np.load(f"{D}/K_train_hardware_full.npy"), np.load(f"{D}/K_test_hardware_full.npy")),
}
n = len(ytr)
off = ~np.eye(n, dtype=bool)


def wilson(k, m, z=1.959964):
    p = k / m
    den = 1 + z * z / m
    c = (p + z * z / (2 * m)) / den
    h = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return c - h, c + h


print("\n=== Test-set performance (n_test = %d) ===" % len(yte))
preds = {}
for name, (Ktr, Kte) in K.items():
    p = SVC(kernel="precomputed").fit(Ktr, ytr).predict(Kte)
    preds[name] = p
    acc, f1 = accuracy_score(yte, p), f1_score(yte, p)
    lo, hi = wilson(int((p == yte).sum()), len(yte))
    tn, fp, fn, tp = confusion_matrix(yte, p).ravel()
    print(f"{name:17s} acc={acc:.3f} (Wilson 95% CI {lo:.3f}-{hi:.3f}) f1={f1:.3f} "
          f"confusion[ALL/AML: TN={tn} FP={fp} FN={fn} TP={tp}]")
names = list(K)
for a in range(3):
    for b in range(a + 1, 3):
        agree = int((preds[names[a]] == preds[names[b]]).sum())
        print(f"identical predictions, {names[a]} vs {names[b]}: {agree}/{len(yte)}")
wrong = {nm: sorted(np.where(preds[nm] != yte)[0].tolist()) for nm in names}
print("misclassified test indices:", wrong)

print("\n=== Kernel statistics, train block off-diagonal (54x54, n_pairs = %d) ===" % off.sum())
for name, (Ktr, _) in K.items():
    print(f"{name:17s} mean={Ktr[off].mean():.4f} std={Ktr[off].std():.4f}")


def expected_shot_only(p, two_sided):
    sd = np.sqrt(p * (1 - p) / SHOTS) * (np.sqrt(2) if two_sided else 1.0)
    return float((sd * np.sqrt(2 / np.pi)).mean())


print("\n=== Deviation from exact noiseless kernel (train block off-diag) ===")
p_tr = K_ideal_tr[off]
for name in ["noisy simulation", "real hardware"]:
    d = np.abs(K[name][0] - K_ideal_tr)[off]
    print(f"{name:17s} mean|diff|={d.mean():.4f} max|diff|={d.max():.4f} "
          f"| shot-noise-only expected mean|diff|={expected_shot_only(p_tr, False):.4f}")
d = np.abs(K["real hardware"][0] - K["noisy simulation"][0])[off]
print(f"hardware vs noisy sim (both sampled): mean|diff|={d.mean():.4f} max|diff|={d.max():.4f} "
      f"| shot-noise-only expected mean|diff|={expected_shot_only(p_tr, True):.4f}")

print("\n=== Deviation from exact noiseless kernel (test block, all %d entries) ===" % K_ideal_te.size)
p_te = K_ideal_te.ravel()
for name in ["noisy simulation", "real hardware"]:
    d = np.abs(K[name][1] - K_ideal_te).ravel()
    print(f"{name:17s} mean|diff|={d.mean():.4f} max|diff|={d.max():.4f} "
          f"| shot-noise-only expected mean|diff|={expected_shot_only(p_te, False):.4f}")

dd = (K["real hardware"][0] - K["noisy simulation"][0])[off]
print(f"\nPaired mean (hardware - noisy sim), train off-diag: {dd.mean():+.4f} "
      f"(naive SE treating pairs as independent: {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}; pairs share "
      f"circuits/samples, so indicative only)")
print("\nSigned mean (sampled - exact), train off-diag [bias direction]:")
for name in ["noisy simulation", "real hardware"]:
    print(f"{name:17s} {np.mean((K[name][0] - K_ideal_tr)[off]):+.4f}")
