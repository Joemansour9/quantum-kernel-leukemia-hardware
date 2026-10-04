"""
Step 3 - Noiseless simulation baseline: quantum kernel SVM vs classical SVM.

Quantum kernel via ZZFeatureMap on a noiseless simulator, at the full (unscaled)
angle range; the reference point for the noisy simulation (Step 4) and the
hardware runs (hardware/06).
"""
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")

    n_qubits = X_train.shape[1]

    # --- Classical baseline (RBF kernel SVM) ---
    clf_classical = SVC(kernel="rbf")
    clf_classical.fit(X_train, y_train)
    y_pred_classical = clf_classical.predict(X_test)
    acc_classical = accuracy_score(y_test, y_pred_classical)
    f1_classical = f1_score(y_test, y_pred_classical)

    print("=== Classical RBF SVM ===")
    print(f"Accuracy: {acc_classical:.3f}, F1: {f1_classical:.3f}")
    print(classification_report(y_test, y_pred_classical, target_names=["ALL", "AML"]))

    # --- Quantum kernel SVM (noiseless simulation, exact statevector fidelity) ---
    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=2, entanglement="linear")
    quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)

    print("\nComputing quantum kernel matrices (noiseless, exact)...")
    K_train = quantum_kernel.evaluate(x_vec=X_train)
    K_test = quantum_kernel.evaluate(x_vec=X_test, y_vec=X_train)

    clf_quantum = SVC(kernel="precomputed")
    clf_quantum.fit(K_train, y_train)
    y_pred_quantum = clf_quantum.predict(K_test)
    acc_quantum = accuracy_score(y_test, y_pred_quantum)
    f1_quantum = f1_score(y_test, y_pred_quantum)

    print("\n=== Quantum Kernel SVM (noiseless simulator) ===")
    print(f"Accuracy: {acc_quantum:.3f}, F1: {f1_quantum:.3f}")
    print(classification_report(y_test, y_pred_quantum, target_names=["ALL", "AML"]))

    # This script runs at the full (unscaled) angle range (scale 1.0), which shows the
    # kernel-concentration problem addressed by the angle-scale selection in 03b/03c;
    # the later steps use the scale stored in chosen_angle_scale.txt.
    np.save(f"{DATA_DIR}/K_train_noiseless_prefix_scale1.0.npy", K_train)
    np.save(f"{DATA_DIR}/K_test_noiseless_prefix_scale1.0.npy", K_test)

    print("\n=== Summary ===")
    print(f"Classical RBF : acc={acc_classical:.3f} f1={f1_classical:.3f}")
    print(f"Quantum (ideal): acc={acc_quantum:.3f} f1={f1_quantum:.3f}")

if __name__ == "__main__":
    main()
