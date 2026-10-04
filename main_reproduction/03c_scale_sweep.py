"""
Step 3c - Fine-grained angle-scale sweep for ZZFeatureMap (reps=1, linear
entanglement) to find the scale that maximizes usable kernel spread and
downstream accuracy, without over-shrinking into a trivial linear kernel.
"""
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    n_qubits = X_train.shape[1]

    scales = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    best = None

    for scale in scales:
        X_train_s = X_train * scale
        X_test_s = X_test * scale

        fmap = ZZFeatureMap(feature_dimension=n_qubits, reps=1, entanglement="linear")
        qk = FidelityQuantumKernel(feature_map=fmap)

        K_train = qk.evaluate(x_vec=X_train_s)
        K_test = qk.evaluate(x_vec=X_test_s, y_vec=X_train_s)

        offdiag = K_train[~np.eye(len(K_train), dtype=bool)]

        # 5-fold CV on training set for a more robust accuracy estimate
        # (avoid overfitting scale choice to the small held-out test set)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = []
        for tr_idx, val_idx in skf.split(X_train_s, y_train):
            K_tr = qk.evaluate(x_vec=X_train_s[tr_idx])
            K_val = qk.evaluate(x_vec=X_train_s[val_idx], y_vec=X_train_s[tr_idx])
            clf = SVC(kernel="precomputed")
            clf.fit(K_tr, y_train[tr_idx])
            pred = clf.predict(K_val)
            cv_scores.append(accuracy_score(y_train[val_idx], pred))
        cv_mean = np.mean(cv_scores)

        clf = SVC(kernel="precomputed")
        clf.fit(K_train, y_train)
        y_pred = clf.predict(K_test)
        test_acc = accuracy_score(y_test, y_pred)
        test_f1 = f1_score(y_test, y_pred, zero_division=0)

        print(f"scale={scale:.2f}  offdiag(mean={offdiag.mean():.3f} std={offdiag.std():.3f})  "
              f"cv_acc={cv_mean:.3f}  test_acc={test_acc:.3f} test_f1={test_f1:.3f}")

        if best is None or cv_mean > best[1]:
            best = (scale, cv_mean, test_acc, test_f1)

    print(f"\nBest scale by CV accuracy: {best[0]} (cv_acc={best[1]:.3f}, test_acc={best[2]:.3f}, test_f1={best[3]:.3f})")

    # Save the chosen scale for downstream steps
    with open(f"{DATA_DIR}/chosen_angle_scale.txt", "w") as f:
        f.write(str(best[0]))

if __name__ == "__main__":
    main()
