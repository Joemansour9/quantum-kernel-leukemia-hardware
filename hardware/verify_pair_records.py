"""Verify both pair-record sets: exact combinatorial coverage, no duplicates/NaN, value range, and
that each job_mapping file is contiguous over the completed-pairs rows."""
import csv, json, os
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
n_train = len(np.load(f"{D}/../main_reproduction/y_train.npy"))
n_test = len(np.load(f"{D}/../main_reproduction/y_test.npy"))
tt = {("train_train", i, j) for i in range(n_train) for j in range(i + 1, n_train)}
te = {("train_test", i, j) for i in range(n_train) for j in range(n_test)}

def check(name, rows_file, map_file, expected):
    rows = [r for r in csv.reader(open(f"{D}/{rows_file}")) if r]
    keys = [(r[0], int(r[1]), int(r[2])) for r in rows]
    vals = np.array([float(r[3]) for r in rows])
    ok = set(keys) == expected and len(keys) == len(set(keys)) and not np.isnan(vals).any()
    jobs = json.load(open(f"{D}/{map_file}"))["jobs"]
    cur, contiguous = 0, True
    for jb in jobs:
        a, b = jb["completed_pairs_rows"]
        contiguous &= (a == cur and b - a == jb["n_circuits"]); cur = b
    contiguous &= (cur == len(rows))
    print(f"{name}: rows={len(rows)} expected={len(expected)} unique={len(set(keys))} exact_match={set(keys)==expected} "
          f"NaN={int(np.isnan(vals).sum())} range=[{vals.min():.5f},{vals.max():.5f}] "
          f"| mapping jobs={len(jobs)} contiguous_and_complete={contiguous} circuits_sum={sum(j['n_circuits'] for j in jobs)}")
    assert ok and contiguous

check("ZZFeatureMap main matrix", "completed_pairs.txt", "job_pair_mapping.json", tt | te)
check("ZFeatureMap ablation   ", "completed_pairs_zfeaturemap_ablation.txt", "job_mapping_zfeaturemap_ablation.json", tt)
