"""
Shared helpers for 12_classical_baselines.py and 13_split_robustness.py.
build_features() replicates 02_feature_select.py exactly (split first; every
fitting step -- Welch t-test gene ranking, StandardScaler, PCA, angle range --
uses the training partition only) and is asserted against the saved
X_train.npy / X_test.npy for the seed-42 split by both callers.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

D = os.path.dirname(os.path.abspath(__file__))
TOP_K, N_QUBITS, PCA_SEED = 40, 4, 42


def load_expression():
    X = pd.read_csv(f"{D}/expression_log.csv", index_col=0)
    y = pd.read_csv(f"{D}/labels.csv", index_col=0)["cancer"]
    return X, (y == "AML").astype(int).values


def split_indices(y_bin, seed):
    idx = np.arange(len(y_bin))
    return train_test_split(idx, y_bin, test_size=0.25, random_state=seed, stratify=y_bin)[:2]


def build_features(X, y_bin, idx_train, idx_test):
    y_tr = y_bin[idx_train]
    Xtr_raw, Xte_raw = X.iloc[idx_train], X.iloc[idx_test]
    t, _ = stats.ttest_ind(Xtr_raw[y_tr == 1].values, Xtr_raw[y_tr == 0].values, axis=0, equal_var=False)
    top = X.columns[np.argsort(-np.abs(t))[:TOP_K]]
    sc = StandardScaler()
    tr_top = sc.fit_transform(Xtr_raw[top].values)
    te_top = sc.transform(Xte_raw[top].values)
    pca = PCA(n_components=N_QUBITS, random_state=PCA_SEED)
    tr_pca, te_pca = pca.fit_transform(tr_top), pca.transform(te_top)
    lo, hi = tr_pca.min(axis=0), tr_pca.max(axis=0)
    ang = lambda a: 2 * np.pi * (a - lo) / (hi - lo) - np.pi
    sc_all = StandardScaler()
    return {
        "angles_train": ang(tr_pca), "angles_test": ang(te_pca),
        "top40_train": tr_top, "top40_test": te_top,
        "all_train": sc_all.fit_transform(Xtr_raw.values), "all_test": sc_all.transform(Xte_raw.values),
        "top_genes": list(top),
    }


def wilson(k, m, z=1.959964):
    p = k / m
    den = 1 + z * z / m
    c = (p + z * z / (2 * m)) / den
    h = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return c - h, c + h
