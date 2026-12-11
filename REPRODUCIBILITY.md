# Reproducibility

How to reproduce, check and cite the results in this repository. The method and results are summarized in `README.md`.

## What can be reproduced, and what cannot

| Part | Reproducible without IBM access? | Notes |
|---|---|---|
| Feature pipeline, exact kernels, scale selection, classical baselines, 100 repeated splits, simulated ablations | Yes | `main_reproduction/01`-`03c`, `10`-`13`, `16` |
| Noisy simulation | Yes | `04` rebuilds the simulator from the archived noise model and a fixed seed; the pull mode needs an IBM account and returns a newer calibration |
| Hardware kernels (ZZ and product-state) | Analysis yes, new measurements no | The measured values are archived (`hardware/completed_pairs*.txt`); running `hardware/06` and `08` again needs an IBM Quantum account with QPU time and would give new samples under a new calibration |
| Tables, numbers and figures of the paper | Yes | `15_paper_assets.py` regenerates them from the saved outputs |
| Input data | Not included | Place the three files described in `README.md` (section Data); `01_load_data.py` verifies their SHA-256 checksums |

## Environment

Reference environment (all saved outputs were produced with it): Python 3.13.9, Windows 11; `qiskit==2.4.1`, `qiskit-aer==0.17.2`, `qiskit-ibm-runtime==0.47.0`, `qiskit-machine-learning==0.9.0`, `scikit-learn==1.7.2`, `numpy==2.3.5`, `scipy==1.16.3`, `pandas==2.3.3`, `matplotlib==3.10.6` (`requirements.txt`, `main_reproduction/ENVIRONMENT.txt`).

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`qiskit-ibm-runtime` is imported by `04` and `09` even when no IBM account is used. Other platforms or linear-algebra libraries may change the last printed digits of eigenvalue-based quantities; the comparisons below are exact on the reference environment.

## Run order

Run from `main_reproduction/` after placing the input data there.

| Step | Script | Reads | Writes / prints | IBM account |
|---|---|---|---|---|
| 1 | `01_load_data.py` | the three input CSV files (checksum-verified) | `expression_log.csv`, `labels.csv` | no |
| 2 | `02_feature_select.py` | step 1 files | `X_train/X_test/y_train/y_test.npy`, `top_genes.txt` | no |
| 3 | `03_noiseless_baseline.py`, `03b_fix_concentration.py`, `03c_scale_sweep.py` | step 2 files | `03`: exact kernels at the full angle range; `03b`: concentration diagnostics (printed only); `03c`: scale sweep and `chosen_angle_scale.txt` | no |
| 4 | `04_noisy_sim.py --noise-model-file ../hardware/calibration/noise_model_04_2026-10-03.pkl` | step 2 files, noise model | `K_train_noisy.npy`, `K_test_noisy.npy` | no (offline mode) |
| 5 | `07_assemble_hardware_matrix.py` | `hardware/completed_pairs.txt` | `K_train_hardware_full.npy`, `K_test_hardware_full.npy` | no |
| 6 | `09_ablation_real_hardware.py` | `hardware/completed_pairs_zfeaturemap_ablation.txt` and job records | `K_train_hardware_zfeaturemap.npy`, ablation statistics | yes (re-fetches job tags) |
| 7 | `10_three_way_comparison.py` | kernels from steps 3-5, archived `K_train_ideal_scale005.npy` | `K_test_ideal_scale005.npy`; three-way comparison and kernel-level deviations | no |
| 8 | `11_entanglement_ablation_sim.py`, `12_classical_baselines.py`, `13_split_robustness.py`, `14_batch_bias_audit.py`, `16_ablation_scale_matched.py` | earlier outputs | analyses named in each file | no |
| 9 | `15_paper_assets.py` | all saved outputs and hardware records, including the results files, job mappings and raw counts of the two supplementary pilots | `manuscript/assets/` (numbers, tables, figures) | no |
| 10 | `17_independent_verification.py`, `18_leakage_check.py` | raw data and saved arrays; `17` also reads the raw counts, job mappings and pair list of the two supplementary pilots | verification reports | no |

`K_train_ideal_scale005.npy` (the exact training kernel at the selected scale 0.05) is an archived input of steps 4, 9, 10, 13, 14 and 15: no script in this run order writes it. Step 10 regenerates it from the features and asserts agreement within 1e-9, step 13 asserts the same for the seed-42 split, and `17` recomputes it independently.

Longest steps: `13` (about 8 minutes on the reference machine) and `04` (several minutes). Step 6 needs an IBM Quantum account only for re-fetching job tags; its saved output is in the repository.

## Supplementary pilots

The two pilots are separate from the main results (see `README.md`, Layout). Each folder holds its pre-registered design (`PREREGISTRATION.md`), scripts `00`-`05`, the saved stdout of the scripts, the raw counts of every circuit (`raw_counts_*.json`), the job mapping and the results file. Run each step from the pilot folder, in this order:

| Step | Pilot 1: `main_reproduction/pilot_mitigation/` | Pilot 2: `main_reproduction/pilot_dd_twirling/` | Reads | IBM account |
|---|---|---|---|---|
| 1 | `01_select_pairs.py` | `01_resolution.py` | `K_train_ideal_scale005.npy`; pilot 2 also the raw counts of pilot 1 | no |
| 2 | `00_preflight_quota.py` | `00_preflight_quota.py` | usage limits and recent jobs of the saved accounts | yes (read-only) |
| 3 | `02_compile_check.py` | `02_compile_check.py` | backend target; compiles the circuits, checks gate counts and the noiseless kernel values | yes (read-only) |
| 4 | `03_run_pilot.py --stage live`, then `--stage batch` | `03_run_pilot.py --stage live`, then `--stage batch --confirmed` | submits the jobs; writes `raw_counts_*.json` and the job mapping | yes (uses QPU time) |
| 5 | `04_analyze_pilot.py` | `04_analyze_pilot.py` | the raw counts and `pilot_pairs.csv` (pilot 1 also `hardware/completed_pairs.txt`); writes the results JSON and a figure | no |
| 6 | `05_verify_independent.py` | `05_verify_independent.py` | the raw counts and the counts stored by the service for each job | yes (read-only) |

Steps 1 and 5 reproduce the reported pilot values offline; the saved stdout of these scripts is the expected output. `15_paper_assets.py` and `17_independent_verification.py` read the results files, job mappings and raw counts of both pilots, so both pilot folders must be present when they run. The output of `00_preflight_quota.py` is not included in this repository.

## How to check that a run reproduces the stored results

1. **Script outputs.** Each script's stdout is stored as `<script>_output.txt`. Rerun the script and compare stdout with that file, ignoring library warning lines (they contain machine-specific paths). The expected result is no difference.
2. **Paper assets.** `15_paper_assets.py` rewrites `manuscript/assets/numbers.tex` and the tables; they should be byte-identical to the committed files. Figures are regenerated; compare them visually.
3. **Independent recomputation.** `17_independent_verification.py` recomputes every reported figure directly from the raw data and the saved records, without the parsed output text, and prints one line per figure and a final line of the form `independent recomputation: N checks, 0 mismatches`.
4. **Leakage test.** `18_leakage_check.py` ends with `LEAKAGE CHECK: PASSED`. It re-runs the feature script, shows that replacing the test patients' expression values or labels changes nothing that is fitted, and shows with a positive control that perturbing a training patient does.
5. **Hardware records.** `hardware/verify_pair_records.py` checks that the pair files cover every train-train and train-test pair exactly once, with no missing values and every value in [0, 1], and that the job records are contiguous over the pair rows.
6. **File integrity.** `SHA256SUMS.txt` lists the SHA-256 of every file in this repository, except itself. Verify with `sha256sum -c SHA256SUMS.txt` (Linux, macOS, Git Bash) or compare `Get-FileHash` output (PowerShell). `.gitattributes` disables line-ending conversion, so a checkout is byte-identical to the committed files and the checksums hold on every platform.

## Randomness and fixed settings

| Setting | Value |
|---|---|
| Train/test split (stratified 75/25) | `random_state=42` (54 train, 18 test) |
| Repeated splits | seeds 0-99, whole pipeline refit per split |
| Angle-scale grid | 0.05, 0.10, ..., 0.40; 5-fold stratified CV, seed 42; ties go to the smaller scale |
| Ablation fold assignments | seeds 42, 0, 1, 7, 123 |
| Classical baselines | tuning by 5-fold CV (seed 42) on the training set only; random forest 500 trees, seed 42 |
| Noisy simulation | 1024 shots per kernel entry, simulator seed 12345, optimization level 1, noise model archived |
| Hardware | 1024 shots per circuit, optimization level 1, physical qubits 0-3, no error mitigation or suppression in the main results (the supplementary pilots are described in their folders) |

With these settings the exact-simulation scripts are deterministic, and the noisy simulation reproduced its stored matrices bit for bit when rerun from the archived noise model.

## Treatment of sampled kernels

The noisy-simulation and hardware kernel matrices are used as sampled, without projection onto the positive-semi-definite cone (`enforce_psd=False` in `04`). The sampled training matrices are therefore not exactly positive semi-definite; their negative eigenvalues are reported in the paper and recomputed by `17`.

## Mapping from the paper to the repository

- Every reported numerical result in the manuscript is sourced from macros defined in `manuscript/assets/numbers.tex`, which `main_reproduction/15_paper_assets.py` generates from the saved outputs. A few descriptive settings and counts in the Methods (seeds, grids, shot count, the pair counts 1,431 and 972) are typed in the text; they are the settings listed under "Randomness and fixed settings" above and the counts checked by `hardware/verify_pair_records.py`.
- Each macro in `numbers.tex` is annotated with the output file, record or derivation it comes from.
- `17_independent_verification.py` prints one line per check and ends with `independent recomputation: 181 checks, 0 mismatches`. The 181 checks are of two kinds: 173 each recompute one macro of `numbers.tex`, and 8 are not macros (they are the eight rows of the scale-sweep table, `tab_scale.tex`, one per angle scale, recomputed from the saved features and compared with `03c_scale_sweep_output.txt`). `17` thus recomputes 173 of the 211 macros (82%) directly from the raw data, the saved arrays, the archived hardware records and the raw counts of the supplementary pilots, without using the parsed output text, and reports any mismatch.
- The other 38 macros are not recomputed by `17`; they are taken from the saved outputs and service records: 9 software versions, simulator seed, noise-model calibration date and shot count; 3 service-reported QPU-usage totals; 9 logical and compiled circuit statistics; and 17 derived summaries of saved outputs (configuration sweeps, nested scale selection, ablation statistics). (Counts refer to this release.)
- Tables are `manuscript/assets/tab_*.tex` and figures are `manuscript/assets/fig*.{pdf,eps,png}`. Numbers, tables and figures are all produced by `main_reproduction/15_paper_assets.py` from the saved outputs and hardware records.

## Release

The repository release prepared for manuscript submission is tagged **`v1.0.0-paper-submission`**. To obtain exactly that state:

```bash
git clone https://github.com/Joemansour9/quantum-kernel-leukemia-hardware.git
cd quantum-kernel-leukemia-hardware
git checkout v1.0.0-paper-submission
```

Cite the tagged release (and its archive DOI, when available) rather than the moving default branch; see `CITATION.cff`. If the repository is not yet public when you read this, request access from the corresponding author (address in `CITATION.cff`).
