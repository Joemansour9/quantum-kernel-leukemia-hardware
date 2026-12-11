"""Pilot mitigation study, step 1: choose the 200 training pairs.

Selection uses only the exact (noiseless) ZZ kernel at angle scale 0.05, K_train_ideal_scale005.npy.
No hardware result is read. Rule (fixed in PREREGISTRATION.md):
  * candidates: the 1,431 off-diagonal pairs (i < j) of the 54 x 54 training kernel, in row-major order;
  * 8 bins of equal width between the smallest and largest candidate value;
  * 25 pairs drawn from every bin without replacement, numpy default_rng(SEED);
  * output sorted by (i, j).
Output: pilot_pairs.csv (i, j, bin, k_exact).
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.dirname(HERE)
SEED = 20261004
N_BINS = 8
PER_BIN = 25

K = np.load(f"{MAIN}/K_train_ideal_scale005.npy")
iu, ju = np.triu_indices(K.shape[0], 1)
vals = K[iu, ju]
edges = np.linspace(vals.min(), vals.max(), N_BINS + 1)
bin_of = np.minimum(np.digitize(vals, edges[1:-1]), N_BINS - 1)

rng = np.random.default_rng(SEED)
chosen = []
for b in range(N_BINS):
    members = np.flatnonzero(bin_of == b)
    assert len(members) >= PER_BIN, (b, len(members))
    chosen.extend(rng.choice(members, size=PER_BIN, replace=False).tolist())
chosen = sorted(chosen, key=lambda c: (iu[c], ju[c]))
assert len(chosen) == N_BINS * PER_BIN == len(set(chosen))

with open(f"{HERE}/pilot_pairs.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["i", "j", "bin", "k_exact"])
    for c in chosen:
        w.writerow([int(iu[c]), int(ju[c]), int(bin_of[c]), repr(float(vals[c]))])

print(f"candidates: {len(vals)} off-diagonal training pairs; seed {SEED}; {N_BINS} equal-width bins x {PER_BIN} pairs")
print("bin edges:", np.round(edges, 4).tolist())
print("candidates per bin:", np.bincount(bin_of, minlength=N_BINS).tolist())
sel = vals[chosen]
print(f"selected: {len(chosen)} pairs; exact kernel value min {sel.min():.4f}, mean {sel.mean():.4f}, max {sel.max():.4f}")
print("selected per bin:", np.bincount(bin_of[chosen], minlength=N_BINS).tolist())
