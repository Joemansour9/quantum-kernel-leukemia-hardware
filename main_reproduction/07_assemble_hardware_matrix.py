"""
Step 7 - Assemble the complete real-hardware kernel matrix from
completed_pairs.txt (2,403/2,403 pairs, collected in 11 jobs on
ibm_marrakesh, features fit on the training partition only, angle_scale=0.05) and
produce the real three-way comparison: noiseless sim / noisy sim /
real hardware.
"""
import csv
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
HW_DIR = os.path.join(os.path.dirname(DATA_DIR), "hardware")

def main():
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    n_train, n_test = len(y_train), len(y_test)

    K_train = np.eye(n_train)
    K_test = np.zeros((n_test, n_train))

    rows = list(csv.reader(open(f"{HW_DIR}/completed_pairs.txt")))
    assert len(rows) == 2403, f"expected 2403 rows, got {len(rows)}"

    for t, i, j, val in rows:
        i, j, val = int(i), int(j), float(val)
        if t == "train_train":
            K_train[i, j] = val
            K_train[j, i] = val
        else:  # train_test: i = train idx, j = test idx
            K_test[j, i] = val

    np.save(f"{DATA_DIR}/K_train_hardware_full.npy", K_train)
    np.save(f"{DATA_DIR}/K_test_hardware_full.npy", K_test)

    offdiag = K_train[~np.eye(n_train, dtype=bool)]
    print(f"Assembled K_train {K_train.shape}, K_test {K_test.shape}")
    print(f"K_train off-diag: mean={offdiag.mean():.4f} std={offdiag.std():.4f}")

    clf = SVC(kernel="precomputed")
    clf.fit(K_train, y_train)
    y_pred = clf.predict(K_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n=== Real hardware (full 54-train/18-test matrix, ibm_marrakesh) ===")
    print(f"Accuracy: {acc:.3f}, F1: {f1:.3f}")
    print(classification_report(y_test, y_pred, target_names=["ALL", "AML"]))

    print("\nThree-way comparison (exact / noisy simulation / hardware): see 10_three_way_comparison.py")

if __name__ == "__main__":
    main()
