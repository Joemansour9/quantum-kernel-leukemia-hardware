"""
Step 2 - Reduce 7129 genes to a small feature set usable on real qubits.

Split into train/test first, then select the top-k most discriminative genes via
a univariate test (absolute Welch t-statistic between ALL/AML groups, using
only the training set's labels), then standardize + PCA down to N_QUBITS
components -- fit on training data only, applied to the test set via the
same fitted transformers. No step that touches the test set's data or labels
happens before the split, so the feature pipeline has no train/test leakage
(tested in 18_leakage_check.py).
"""
import os
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
N_QUBITS = 4          # small enough to run cheaply on real IBM hardware
TOP_K_GENES = 40       # pre-filter before PCA
RANDOM_STATE = 42

def main():
    X = pd.read_csv(f"{DATA_DIR}/expression_log.csv", index_col=0)
    y = pd.read_csv(f"{DATA_DIR}/labels.csv", index_col=0)["cancer"]

    y_bin = (y == "AML").astype(int).values  # 1 = AML, 0 = ALL

    # Split FIRST -- every fitting step below (gene ranking, scaler, PCA, angle
    # range) uses only the training partition, so the test set's data and
    # labels never influence feature selection or transform parameters.
    idx = np.arange(len(y_bin))
    idx_train, idx_test, y_train, y_test = train_test_split(
        idx, y_bin, test_size=0.25, random_state=RANDOM_STATE, stratify=y_bin
    )
    X_train_raw = X.iloc[idx_train]
    X_test_raw = X.iloc[idx_test]

    # Univariate gene ranking: two-sample t-test per gene, rank by |t| -- TRAIN ONLY
    all_vals = X_train_raw[y_train == 0].values
    aml_vals = X_train_raw[y_train == 1].values
    tstats, pvals = stats.ttest_ind(aml_vals, all_vals, axis=0, equal_var=False)
    order = np.argsort(-np.abs(tstats))
    top_genes = X.columns[order[:TOP_K_GENES]]

    X_train_top = X_train_raw[top_genes].values
    X_test_top = X_test_raw[top_genes].values

    # Standardize then PCA to N_QUBITS components -- fit on TRAIN, apply to TEST
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train_top)
    X_test_std = scaler.transform(X_test_top)

    pca = PCA(n_components=N_QUBITS, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_std)
    X_test_pca = pca.transform(X_test_std)

    print(f"Top {TOP_K_GENES} genes by |t-stat| (train-only) -> PCA to {N_QUBITS} components (train-fit)")
    print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"Cumulative: {pca.explained_variance_ratio_.sum():.3f}")

    # Scale PCA components to a range suitable for angle encoding (roughly [-pi, pi]),
    # using the TRAINING set's min/max -- the test set may fall slightly outside this
    # range, which is expected and correct (it's not allowed to define its own range).
    comp_min, comp_max = X_train_pca.min(axis=0), X_train_pca.max(axis=0)
    X_train = 2 * np.pi * (X_train_pca - comp_min) / (comp_max - comp_min) - np.pi
    X_test = 2 * np.pi * (X_test_pca - comp_min) / (comp_max - comp_min) - np.pi

    out_of_range = np.sum((X_test < -np.pi) | (X_test > np.pi))
    print(f"Test-set angle values outside [-pi,pi] (train-derived range): {out_of_range} / {X_test.size}")

    np.save(f"{DATA_DIR}/X_train.npy", X_train)
    np.save(f"{DATA_DIR}/X_test.npy", X_test)
    np.save(f"{DATA_DIR}/y_train.npy", y_train)
    np.save(f"{DATA_DIR}/y_test.npy", y_test)

    with open(f"{DATA_DIR}/top_genes.txt", "w") as f:
        f.write("\n".join(top_genes))

    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
    print(f"Train label balance: {np.bincount(y_train)}, Test: {np.bincount(y_test)}")

if __name__ == "__main__":
    main()
