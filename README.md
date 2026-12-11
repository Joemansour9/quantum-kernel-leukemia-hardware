# Hardware characterization of a four-qubit quantum kernel for leukemia gene-expression classification

Code, saved outputs, IBM Quantum job records and calibration snapshots for a complete hardware measurement of a 4-qubit `ZZFeatureMap` kernel
(2,403 kernel entries) and a hardware product-state ablation (1,431 kernel entries), on the Golub et al. AML/ALL leukemia gene-expression data.
The same kernel is also evaluated with exact simulation and noisy simulation, and compared with classical baselines.

## Associated manuscript

Joe Mansour and Bharanidharan Shanmugam.

"Hardware characterization of a four-qubit quantum kernel for leukemia gene-expression classification."

This repository contains the code, saved outputs, hardware records and manuscript assets for the manuscript above.

Repository release:
`v1.0.0-paper-submission`

## Methodology

1. **Data.** 72 patients (47 ALL, 25 AML) x 7,129 probe sets; values floored at 1 and log10-transformed (`01_load_data.py`).
2. **Features (training partition only).** Stratified 75/25 split (seed 42; 54 training and 18 test patients), then, fitted on the training
   partition only: Welch t-test ranking to the top 40 genes, standardization, PCA to 4 components, and a min-max map of each component to the angle
   range (`02_feature_select.py`, `pipeline_utils.py`). `18_leakage_check.py` tests that no test-patient data or label influences a fitted step.
3. **Kernel.** Fidelity quantum kernel k(x, x') = |<phi(x')|phi(x)>|^2 for `ZZFeatureMap(4, reps=1, entanglement="linear")` with angles multiplied
   by a scale s. s is chosen from {0.05, ..., 0.40} by 5-fold stratified cross-validation on the training set (`03c_scale_sweep.py`; s = 0.05).
   On hardware and in noisy simulation k is estimated as the all-zeros frequency of U^dagger(x')U(x) with 1024 shots per circuit. In the main results no error mitigation
   is used; in two supplementary pilots on 200 training pairs (readout-error correction; dynamical decoupling and gate twirling) most of the deviation was not recovered. The classifier is `SVC(kernel="precomputed", C=1)`.
4. **Noisy simulation.** Aer noise model built from the `ibm_marrakesh` calibration data (`04_noisy_sim.py`; model saved in `hardware/calibration/`).
5. **Hardware.** Complete ZZ-kernel measurement on `ibm_marrakesh`, in 11 jobs (`hardware/06_pair_batch_kernel.py`):
   - 1,431 train-train entries
   - 972 train-test entries
   - 2,403 total measured kernel entries

   The 54 diagonal entries of the training matrix equal 1 by construction and are not measured. Completeness (every pair exactly once, no missing
   values) is checked by `hardware/verify_pair_records.py`. The product-state `ZFeatureMap` ablation measured the 1,431 train-train entries in 4 jobs
   (`hardware/08_ablation_zfeaturemap_hardware.py`). Every job is tagged with its pair range and re-fetched from the service to verify the tag
   (`hardware/job_usage_audit.py`). Qubits 0-3, optimization level 1, default shots 1024.
6. **Comparisons.** Three-way kernel comparison on the seed-42 split (`10`), classical baselines on the same split (`12`), 100 repeated stratified
   splits with the whole pipeline refit per split (`13`), per-job and per-calibration-regime deviation (`14`), entanglement ablation on hardware and in
   simulation, at equal and at tuned angle scale (`09`, `11`, `16`).
7. **Independent recomputation.** `17_independent_verification.py` recomputes every reported figure directly from the raw data and saved records.

## Results (value and source output file)

- **Seed-42 split:** exact-simulation, noisy-simulation and hardware kernels and the classical baselines all reach 17/18 (0.944) and misclassify the
  same test patient (`10_three_way_comparison_output.txt`, `12_classical_baselines_output.txt`).
- **100 repeated splits (simulation only):** mean test accuracy 0.931 for the quantum kernel with per-split scale selection and 0.963 for an RBF SVM
  on the same four features; the paired difference is about -0.03 (`13_split_robustness_output.txt`).
- **Hardware kernel deviation:** mean absolute deviation from the exact kernel 0.0363 per entry, against 0.0104 expected from 1024-shot sampling
  alone (`10_three_way_comparison_output.txt`); the deviation is present under each of the recorded calibrations (`14_batch_bias_audit_output.txt`). In the supplementary pilots the mean signed deviation on the 200 common pairs varied between sessions (`main_reproduction/pilot_mitigation/pilot_results.json`, `main_reproduction/pilot_dd_twirling/pilot_ddtw_results.json`).
- **Entanglement ablation:** at equal angle scale (0.05) the ZZ kernel outperforms a product-state kernel on hardware and in simulation; a product-state
  kernel with a tuned scale matches or exceeds the ZZ kernel (`09`, `11`, `16`).
- **Supplementary pilots** (readout-error correction; dynamical decoupling and gate twirling; 200 training pairs each; pre-registered designs, raw counts and results): `main_reproduction/pilot_mitigation/` and `main_reproduction/pilot_dd_twirling/`.

Limitations: no error mitigation in the main results; hardware kernels cover one train/test split; calibration changed several times during the runs; the hardware
ablation was run at scale 0.05 only; the repeated-split analysis is simulation only.

## Repository philosophy

All reported manuscript numbers are generated from saved outputs rather than being hard-coded.

- `numbers.tex`
- the tables
- the figures

are derived automatically by `main_reproduction/15_paper_assets.py`.

### Generated and archived files

| Kind | Files | Origin |
|---|---|---|
| Archived primary records (not regenerable from this repository) | `hardware/completed_pairs*.txt`, `hardware/job_*mapping*.json`, `hardware/calibration/` (snapshots, `calibration_in_effect_per_job.json`, noise model and its metadata) | hardware measurements and IBM service records, saved as obtained |
| Archived input matrix | `main_reproduction/K_train_ideal_scale005.npy` | exact training kernel at the selected scale; step 10 regenerates it and asserts agreement (see `REPRODUCIBILITY.md`) |
| Generated by the numbered scripts, shipped for convenience (regenerable) | `X_*.npy`, `y_*.npy`, `top_genes.txt`, `chosen_angle_scale.txt`, the other `K_*.npy` (exact: `03`, `10`; noisy: `04` from the archived noise model; hardware: `07` and `09` from the archived pair files), `13_split_robustness_rows.csv`, every `<script>_output.txt` | `main_reproduction/01`-`18` |
| Generated paper assets | `manuscript/assets/numbers.tex`, `tab_*.tex`, `fig*` | `main_reproduction/15_paper_assets.py` from the saved outputs |
| Not shipped | the three input data files; `expression_log.csv` and `labels.csv` | see Data; the last two are regenerated locally by `01_load_data.py` |
| Integrity manifest | `SHA256SUMS.txt` | written when the repository folder is built |

## Layout

| Path | Contents |
|---|---|
| `main_reproduction/` | Analysis pipeline `01`-`18`, the saved stdout of every script (`<script>_output.txt`), derived features and kernel matrices (`K_*.npy`), `ENVIRONMENT.txt`. The three input data files are not included (see Data). |
| `main_reproduction/pilot_mitigation/` | Supplementary pilot 1 (readout-error correction): pre-registered design (`PREREGISTRATION.md`), the list of 200 training pairs (`pilot_pairs.csv`), scripts `00`-`05` and `pilot_common.py` with their saved stdout (not for `00_preflight_quota.py`), the raw counts of every circuit (`raw_counts_*.json`), the job mapping (`job_mapping_pilot.json`), the results (`pilot_results.json`) and a figure. |
| `main_reproduction/pilot_dd_twirling/` | Supplementary pilot 2 (dynamical decoupling and gate twirling): pre-registered design (`PREREGISTRATION.md`), the same pair list, scripts `00`-`05` (`01_resolution.py` computes the resolution of the design) and `ddtw_common.py` with their saved stdout (not for `00_preflight_quota.py`), the raw counts of every circuit (`raw_counts_*.json`), the job mapping (`job_mapping_ddtw.json`), the results (`pilot_ddtw_results.json`) and a figure. |
| `hardware/` | Submission scripts `06` and `08`; job-to-pair mappings (`job_pair_mapping.json`, `job_mapping_zfeaturemap_ablation.json`); completed-pair records (`completed_pairs*.txt`, one row per kernel entry: type, i, j, value); calibration snapshots, the per-job calibration record and the saved noise model (`calibration/`); record checks (`verify_pair_records.py`, `job_usage_audit.py`, `calibration_regimes_audit.py`, `circuit_resources_audit.py`) with their saved outputs. |
| `manuscript/assets/` | Numbers (`numbers.tex`), tables and figures generated from the saved outputs by `main_reproduction/15_paper_assets.py`. |

## Reproducing

See `REPRODUCIBILITY.md` for the environment, what each step reads and writes, how to check that a run reproduces the stored results, the fixed seeds, and file checksums (`SHA256SUMS.txt`).

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd main_reproduction
# first place data_set_ALL_AML_train.csv, data_set_ALL_AML_independent.csv and actual.csv in this folder (see Data)
python 01_load_data.py && python 02_feature_select.py && python 03_noiseless_baseline.py
python 03b_fix_concentration.py && python 03c_scale_sweep.py
python 04_noisy_sim.py --noise-model-file ../hardware/calibration/noise_model_04_2026-10-03.pkl   # offline; see the script header
python 07_assemble_hardware_matrix.py && python 09_ablation_real_hardware.py && python 10_three_way_comparison.py
python 11_entanglement_ablation_sim.py && python 12_classical_baselines.py && python 13_split_robustness.py   # 13: about 8 minutes
python 14_batch_bias_audit.py && python 16_ablation_scale_matched.py
python 15_paper_assets.py
python 17_independent_verification.py      # recompute every reported figure from raw data
python 18_leakage_check.py                 # fit/eval leakage test
```

Each script prints to stdout; the stored `<script>_output.txt` is that output. A rerun reproduces it apart from library warning lines, which contain
machine-specific paths. Software versions are in `requirements.txt` and `main_reproduction/ENVIRONMENT.txt`.

Steps that need an IBM Quantum account: `04_noisy_sim.py` in pull mode, `09_ablation_real_hardware.py` (re-fetches job tags), `hardware/06`, `hardware/08`
and the `hardware/*_audit.py` scripts. All results derived from hardware are stored (`hardware/completed_pairs*.txt`, `main_reproduction/K_*_hardware_*.npy`),
so the analysis steps that use them run offline. Credentials are not stored in this repository; the scripts read them from the `IBM_QUANTUM_TOKEN`
environment variable or from an account saved with `QiskitRuntimeService.save_account`.

Supplementary pilots (separate from the main results; the analyses run offline from the stored raw counts):

```bash
cd main_reproduction/pilot_mitigation && python 01_select_pairs.py && python 04_analyze_pilot.py
cd ../pilot_dd_twirling && python 01_resolution.py && python 04_analyze_pilot.py
```

In each pilot folder, `04_analyze_pilot.py` reads the `raw_counts_*.json` files (pilot 1 also `hardware/completed_pairs.txt`) and writes the results file and a figure; `01_resolution.py` of pilot 2 reads the raw counts of pilot 1; the stored `*_output.txt` files are the stdout of these scripts. `00_preflight_quota.py`, `02_compile_check.py`, `03_run_pilot.py` and `05_verify_independent.py` need an IBM Quantum account (`05_verify_independent.py` re-fetches the stored counts from the service). `15_paper_assets.py` and `17_independent_verification.py` read the pilot results, job mappings and raw counts for the macros of the supplementary pilots, so both pilot folders must be present when they run.

## Notes

- **Pickle file.** `hardware/calibration/noise_model_04_2026-10-03.pkl` is a Python pickle of an Aer `NoiseModel`. Unpickling can execute arbitrary code;
  load it only from a copy whose checksum matches the archived release. Its backend, calibration timestamp, coupling map and basis gates are in `..._meta.json`.
- **Records.** Job IDs, tags and calibration values are those reported by the IBM Quantum service for `ibm_marrakesh` (T1, T2, readout error and CZ error
  of qubits 0-3). The `account` field of the job records is the name of the saved account used for the submission. Local paths and instance names in
  text files are replaced by placeholders (`<PROJECT_DIR>`, `<HOME>`, `<USER_ID>`, `<INSTANCE>`).

## Data

The Golub et al. leukemia microarray data (72 patients, 7,129 probe sets) are intentionally **not included** in this repository. The study used the dataset of:

> Golub, T. R. et al. Molecular classification of cancer: class discovery and class prediction by gene expression monitoring.
> *Science* 286, 531-537 (1999). https://doi.org/10.1126/science.286.5439.531

The study used a third-party copy of the Golub dataset, obtained from https://github.com/gayathrig21/GeneExpressionDataset.
Redistribution rights for that copy have not been verified, therefore the raw data are not redistributed here. Please cite the original publication.
To reproduce the analysis, obtain the same three files and place them, unmodified, in `main_reproduction/`:

| File | Content | SHA-256 |
|---|---|---|
| `data_set_ALL_AML_train.csv` | 38 patients | `697e46bc396878dcd735a28cf56f04dd7be82d7e35a05c96a104a314c15b6f0b` |
| `data_set_ALL_AML_independent.csv` | 34 patients | `d89649c714ae356ff3f9ea79aef024e3932096d71b72600592c0baaef830de6c` |
| `actual.csv` | patient labels | `af291eced4116e257af0b73043e83b55d9b42f0d815440a4c5bc72424d2f44e1` |

The checksums are those of the files as used in the study (CRLF line endings). `01_load_data.py` verifies them before reading anything and stops with an
explanatory message if a file is missing or differs. A copy that differs only in line endings (LF instead of CRLF) is accepted, and the script says so.
`expression_log.csv` and `labels.csv` are generated from the three files by `01_load_data.py`; they are not included because they contain the same data.
All later steps read these two generated files, so run step 1 first.

## Citation and release

See `CITATION.cff`. The repository release prepared for manuscript submission is tagged `v1.0.0-paper-submission`; cite the tagged release rather than the default branch.

## License

Code: MIT License (see `LICENSE`). Derived results, figures and tables in this repository: CC BY 4.0. The Golub et al. data are not part of this repository and remain subject to the terms of their source.
