"""
Quantum-kernel classification of leukemia gene expression.
Step 1 - Load and preprocess the Golub et al. (1999) leukemia dataset (AML vs ALL).

Source: the Golub training set (38 patients) and independent set (34 patients) CSVs,
        pooled to 72 patients x 7,129 probe sets; the two sets are re-partitioned in step 2.

The three input files are not part of this repository. Place them in this folder; before anything is read
they are checked against the SHA-256 checksums of the files used in the study (see README, section Data).
"""
import hashlib
import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_URL = "https://github.com/gayathrig21/GeneExpressionDataset"   # third-party copy used in the study; redistribution rights not verified
# file -> (SHA-256 of the file as used in the study, SHA-256 of the same file with CRLF line endings converted to LF).
# The second value accepts a copy whose line endings were changed by a download or checkout; the content is then identical.
EXPECTED_SHA256 = {
    "data_set_ALL_AML_train.csv": ("697e46bc396878dcd735a28cf56f04dd7be82d7e35a05c96a104a314c15b6f0b",
                                   "0e152ebd7628172e456aa1c094c7535bd78c7020375f303b3bb571fcfbdc2e0e"),
    "data_set_ALL_AML_independent.csv": ("d89649c714ae356ff3f9ea79aef024e3932096d71b72600592c0baaef830de6c",
                                         "b0575e5be09f55dfb55b802a3af8eda580bb5cfe12dcbe7f20f0c43d36e254fd"),
    "actual.csv": ("af291eced4116e257af0b73043e83b55d9b42f0d815440a4c5bc72424d2f44e1",
                   "af291eced4116e257af0b73043e83b55d9b42f0d815440a4c5bc72424d2f44e1"),
}
CRLF, LF = bytes([13, 10]), bytes([10])


def verify_inputs():
    """Stop with an explanatory message unless all three input files are present and match the expected checksums."""
    problems = []
    for name, (raw_hash, lf_hash) in EXPECTED_SHA256.items():
        path = f"{DATA_DIR}/{name}"
        if not os.path.exists(path):
            problems.append(f"  {name}: NOT FOUND in {DATA_DIR}")
            continue
        data = open(path, "rb").read()
        found = hashlib.sha256(data).hexdigest()
        if found == raw_hash:
            continue
        if hashlib.sha256(data.replace(CRLF, LF)).hexdigest() == lf_hash:
            print(f"Note: {name} matches the expected content except for its line endings (LF instead of CRLF).")
            continue
        problems.append(f"  {name}: checksum MISMATCH (found {found[:16]}..., expected {raw_hash[:16]}...)")
    if problems:
        raise SystemExit(
            "Input data check failed:\n" + "\n".join(problems) + "\n\n"
            "The study used the Golub et al. (1999) leukemia files data_set_ALL_AML_train.csv, data_set_ALL_AML_independent.csv and actual.csv.\n"
            f"The study used a third-party copy obtained from {SOURCE_URL}. Redistribution rights for that copy have not been verified, therefore the raw data are not redistributed with this repository.\n"
            f"Place the three files, unmodified, in {DATA_DIR} and rerun. The expected SHA-256 values are listed in this script and in the README (section Data).\n"
            "Proceeding with different data would change every downstream result, so nothing was read or written."
        )


def load_golub_split(csv_path, patient_cols):
    """Parse one of the Golub CSVs (train or independent), which interleaves
    expression value / 'call' (A/P/M present-absent) columns per patient."""
    df = pd.read_csv(f"{DATA_DIR}/{csv_path}")
    # Keep only the numeric expression columns (drop the 'call' columns)
    expr_cols = [c for c in df.columns if c not in ("Gene Description", "Gene Accession Number") and "call" not in c]
    expr = df[expr_cols].apply(pd.to_numeric, errors="coerce")
    expr.index = df["Gene Accession Number"]
    # samples are rows, genes are columns
    expr = expr.T
    expr.index = expr.index.astype(int)
    expr = expr.reindex(patient_cols)
    return expr

def main():
    verify_inputs()
    actual = pd.read_csv(f"{DATA_DIR}/actual.csv")
    labels = actual.set_index("patient")["cancer"]

    train_patients = list(range(1, 39))       # patients 1-38
    indep_patients = list(range(39, 73))       # patients 39-72

    train_expr = load_golub_split("data_set_ALL_AML_train.csv", train_patients)
    indep_expr = load_golub_split("data_set_ALL_AML_independent.csv", indep_patients)

    full_expr = pd.concat([train_expr, indep_expr])
    full_expr = full_expr.reindex(sorted(full_expr.index))

    y = labels.reindex(full_expr.index)
    assert y.isna().sum() == 0, "missing labels"
    assert full_expr.shape == (72, 7129), full_expr.shape

    # Raw intensities are background-subtracted and many are negative or near zero;
    # values below 1 are set to 1 so that the logarithm is defined, then log10 is applied.
    X = full_expr.clip(lower=1)
    X = np.log10(X)

    X.to_csv(f"{DATA_DIR}/expression_log.csv")
    y.to_csv(f"{DATA_DIR}/labels.csv")

    print(f"Loaded {X.shape[0]} patients x {X.shape[1]} genes")
    print(y.value_counts())

if __name__ == "__main__":
    main()
