"""
Step 3b - Diagnose and fix quantum kernel concentration.

Sweeps feature map depth, entanglement pattern, and input scaling to find a
configuration where the kernel matrix actually carries usable similarity
information (non-degenerate off-diagonal spread) before burning real hardware
time on it.
"""
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def kernel_spread_stats(K):
    n = K.shape[0]
    offdiag = K[~np.eye(n, dtype=bool)]
    return offdiag.mean(), offdiag.std(), offdiag.min(), offdiag.max()

def run_config(name, feature_map, X_train, X_test, y_train, y_test):
    qk = FidelityQuantumKernel(feature_map=feature_map)
    K_train = qk.evaluate(x_vec=X_train)
    K_test = qk.evaluate(x_vec=X_test, y_vec=X_train)

    mean, std, mn, mx = kernel_spread_stats(K_train)

    clf = SVC(kernel="precomputed")
    clf.fit(K_train, y_train)
    y_pred = clf.predict(K_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    n_support = len(clf.support_)

    print(f"{name:40s} offdiag(mean={mean:.3f} std={std:.3f} range=[{mn:.3f},{mx:.3f}])  "
          f"acc={acc:.3f} f1={f1:.3f} n_support={n_support}/{len(y_train)}")
    return K_train, K_test, acc, f1

def main():
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    n_qubits = X_train.shape[1]

    print(f"n_qubits={n_qubits}, train={len(y_train)}, test={len(y_test)}\n")
    print("Baseline (angles scaled to [-pi, pi]):")

    configs = []
    for reps in [1, 2]:
        for ent in ["linear", "full"]:
            configs.append((f"ZZFeatureMap reps={reps} ent={ent}",
                             ZZFeatureMap(feature_dimension=n_qubits, reps=reps, entanglement=ent)))
    configs.append(("ZFeatureMap reps=1 (no entanglement)",
                     ZFeatureMap(feature_dimension=n_qubits, reps=1)))
    configs.append(("ZFeatureMap reps=2 (no entanglement)",
                     ZFeatureMap(feature_dimension=n_qubits, reps=2)))

    results = {}
    for name, fmap in configs:
        results[name] = run_config(name, fmap, X_train, X_test, y_train, y_test)

    print("\n--- Now sweeping input scale (angle range) for the best-looking entangled config ---")
    # Rescale train/test to a smaller angle range and retest reps=1/linear,
    # since over-large angle ranges are a common concentration cause.
    for scale in [0.25, 0.5, 1.0]:
        X_train_s = X_train * scale
        X_test_s = X_test * scale
        fmap = ZZFeatureMap(feature_dimension=n_qubits, reps=1, entanglement="linear")
        run_config(f"ZZFeatureMap reps=1 linear, angle_scale={scale}", fmap, X_train_s, X_test_s, y_train, y_test)

if __name__ == "__main__":
    main()
