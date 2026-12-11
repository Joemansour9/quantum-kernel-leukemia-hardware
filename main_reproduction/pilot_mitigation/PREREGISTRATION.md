# Pilot study: readout-error correction of the ZZ hardware kernel (pre-registration)

Registered 2026-10-04, before any job for this pilot was submitted.
Status: supplement. It does not change the main matrices, numbers, tables or figures.

## 1. Question

How much of the deviation of the measured ZZ kernel entries from the exact kernel is removed by a
manual readout (assignment-matrix) correction, compared with the run-to-run scatter of identical runs?

## 2. What the installed software offers (qiskit-ibm-runtime 0.47.0)

* `SamplerOptions` fields: `default_shots`, `dynamical_decoupling`, `twirling` (gate and measurement),
  `execution` (`meas_type`, `init_qubits`, `rep_delay`), `environment`, `simulator`, `max_execution_time`,
  `experimental`. There is no readout-mitigation option, no ZNE and no resilience level for the Sampler.
* Dynamical decoupling and twirling are error-suppression options. Neither is used in this pilot.
* Readout correction is therefore done manually (section 4). It is a post-processing step on raw counts.

## 3. Design

**Pairs.** 200 off-diagonal training pairs of the 54 x 54 ZZ kernel at angle scale 0.05.
Candidates: the 1,431 pairs i < j. Bins: 8 equal-width bins between the smallest and largest exact
kernel value. 25 pairs per bin, drawn without replacement with `numpy.random.default_rng(20261004)`.
Selection uses only `K_train_ideal_scale005.npy` (the exact kernel). Script `01_select_pairs.py`,
output `pilot_pairs.csv` (i, j, bin, exact value), which is fixed by this registration.

**Circuits.** The fidelity circuit of the main run: `ZZFeatureMap(feature_dimension=4, reps=1, entanglement="linear")`
composed with the inverse of itself, built with `ComputeUncompute._construct_circuits` and parameter values
from `_construct_value_list`, with the angle scale 0.05 applied to the stored features exactly as in
`hardware/06_pair_batch_kernel.py`. Transpiled once with
`generate_preset_pass_manager(optimization_level=1, backend=ibm_marrakesh, initial_layout=[0, 1, 2, 3])`
and the single compiled circuit is reused for every pair and every replicate.
The only change from the main run is that physical qubits 0 to 3 are pinned instead of chosen by the
transpiler (all 15 main jobs used exactly these qubits).
Options: `default_shots = 1024`, nothing else (no dynamical decoupling, no twirling).

**Arms.** Three identical unmitigated replicates A, B, C of the same 200 pairs (1024 shots each, 600 circuits).
The correction is applied afterwards to the raw counts of each replicate, so raw and corrected values are
compared on identical counts within each replicate. Raw A against raw B is the scatter control.

**Assignment-matrix circuits.** 16 circuits, one per computational basis state s (an X gate on qubit k when
bit k of s is 1), measured on physical qubits 0 to 3 with the same pass manager and layout, in the same job as
the pilot circuits. The set is measured twice: 8,192 shots per state before the replicates (`AM1`) and 8,192
shots per state after them (`AM2`), 16,384 per state in total. [Amendment 1: originally one set of 16,384 shots
per state before the replicates.] The pooled matrix (counts of `AM1` and `AM2` added) is the primary correction
matrix. `AM1` and `AM2` are also used separately for the drift check (section 7).
Convention: outcome index = integer value of the returned bitstring (qubit 0 is the least significant bit),
the same convention that makes `probabilities.get(0)` the all-zeros frequency in the main pipeline.
`A[m, s]` = fraction of the shots of circuit s that returned outcome m.

**Execution.** One job on `ibm_marrakesh` (632 pubs) containing, in this order, `AM1` (16 assignment circuits,
8,192 shots each), replicate A (200 pairs), replicate B (200), replicate C (200) and `AM2` (16, 8,192 shots each).
Pub ranges: `AM1` 0-15, A 16-215, B 216-415, C 416-615, `AM2` 616-631. One job instead of one job per arm so
that all circuits share one calibration and one queue slot; the arm and pair ranges are recorded as pub-index
ranges in the job mapping file and in the job tag. Account: the open-plan account labelled `personal`; recorded in the mapping file. The job ID is written to the mapping file
right after the job is created, the raw counts of every pub are written to disk immediately on retrieval and
before any analysis, and after re-fetching the circuit count and the arm ranges are confirmed against the
mapping.

## 4. Correction (primary method)

For a pair in replicate r, let `p` be the 16-vector of outcome frequencies (counts / 1024).
Corrected distribution `q = A^-1 p` by direct inversion of the measured 16 x 16 matrix. The corrected
kernel value is `q[0]`. No regularization, no clipping, no constraint in the primary analysis.
Reported on unclipped values for all arms.

Sensitivity checks (reported, never used for the decision):
S1: `q[0]` clipped to [0, 1].
S2: nonnegative, unit-sum least squares `argmin ||A q - p||_2` over the 16-vector (scipy SLSQP, tolerance 1e-12),
then `q[0]`.

## 5. Quantities and decision rule (fixed in advance)

Notation: pair k, replicate r in {A, B, C}; `e_k` exact kernel value; `x_rk` raw value; `z_rk` corrected value
(primary). Deviation = value minus `e_k`. MAD = mean absolute deviation over the 200 pairs.

Reported per replicate, raw and corrected: mean signed deviation and MAD.
Reduction in replicate r: `R_r = MAD_raw_r - MAD_corr_r`. Mean reduction `Rbar` = mean of `R_A, R_B, R_C`.

**Mitigation counts as clearly helping only if all three hold:**
1. `R_r > 0` in every one of the three replicates;
2. `Rbar` exceeds its bootstrap standard error `SE(Rbar)`;
3. `Rbar` exceeds the spread of the reduction across replicates, the sample standard deviation (n - 1) of
   `R_A, R_B, R_C`.

Otherwise the result is reported as: the correction recovered little. A 95 % percentile interval of `Rbar` is
reported for description only.

**Scatter control (raw A against raw B), reported separately from the decision:**
* `|MAD_A - MAD_B|` with its paired bootstrap standard error (pairs resampled, same pairs for A and B).
* Entry-wise mean `|x_Ak - x_Bk|` over the same 200 entries, with its bootstrap standard error, against the
  analytic two-sample reference: the mean over pairs of `E|X - Y| / 1024` for independent
  `X, Y ~ Binomial(1024, p_k)`, computed exactly from the binomial distribution.
  Primary: `p_k = e_k`, which gives **0.01417** for these 200 pairs (normal approximation 0.01417; the
  single-sample reference is 0.01002; the value 0.0147 quoted for the full matrix differs because it averages
  over all 2,862 entries).
  Secondary: `p_k` = mean of the raw values of A, B, C for that pair.
* Interpretation rule, fixed now: if the observed mean `|x_A - x_B|` exceeds the primary reference by more
  than 2 bootstrap standard errors, the report states that run-to-run scatter exceeds shot noise.
* The same two quantities for A against C and B against C are reported descriptively.

## 6. Bootstrap

B = 5,000 resamples, `numpy.random.default_rng(7)`. In every resample:
(a) the 200 pair indices are resampled with replacement, the same indices for all replicates;
(b) the calibration is resampled: for every basis state s and for each of `AM1` and `AM2` separately, a multinomial
draw of 8,192 shots with that set's observed column as probabilities; the two draws are added and normalised,
giving a new pooled matrix `A*`;
(c) the corrected values of the resampled pairs are recomputed from the stored raw 16-outcome counts with `A*`,
and all statistics of section 5 are recomputed.
The standard error is the standard deviation over the 5,000 resamples. Resamples with a singular `A*` are
counted and reported.

## 7. Additional reporting (no decision role)

* Calibration in effect for the job (backend `calibration_last_update` and per-qubit values) and the job's
  start and finish times.
* Assignment matrix (pooled, and `AM1`, `AM2` separately): 2-norm condition number, smallest singular value,
  whether any regularization was needed (none is applied), the largest off-diagonal readout flip fractions.
* Drift check between `AM1` and `AM2` (no decision role): the largest absolute entry difference, the Frobenius
  norm of the difference, and for each of the 256 entries the z-score
  `(a1 - a2) / sqrt(pbar (1 - pbar) (1/8192 + 1/8192))` with `pbar` the pooled fraction (entries with
  `pbar = 0` skipped). Reported: the largest |z| and the number of entries with |z| > 3 (about 0.7 expected by
  chance). Fixed interpretation: more than 5 such entries is reported as readout drift during the run.
  The primary analysis is also recomputed with `AM1` alone and with `AM2` alone and reported as sensitivity.
* Fraction of corrected 16-outcome distributions with any entry below -1e-12, and fraction of corrected
  `q[0]` values outside [0, 1].
* Results by exact-kernel bin.
* The 200 pairs' values from the main run (`hardware/completed_pairs.txt`), compared with the pilot raw
  values, as a cross-session reference.
* Figure: deviation against exact kernel value, raw A, B, C and corrected A, B, C, saved in this folder.
* Independent verification: a second script that does not import the analysis code recomputes every
  reported number from the raw counts file.

## 8. Checks before the real batch (acceptance criteria)

1. The compiled pilot circuit has 10 CZ, depth 73, 4 measurements, gate counts
   `{cz: 10, measure: 4, rz: 70, sx: 28}` and acts only on physical qubits 0 to 3, identical to the main run
   (`hardware/circuit_resources_audit_output.txt`).
2. For at least five pairs spanning the bins, the noiseless all-zeros probability of the compiled circuit
   (restricted to the four active qubits) equals the exact kernel value of the main pipeline to 1e-9.
3. Live test with the same code on the submission path, as two jobs: 3 pair circuits (1024 shots) and one
   assignment circuit (state 0000) at 8,192 shots, the per-circuit shot count of the real batch. [Amendment 1.]
   The job tags are verified by re-fetching each job; the returned pub count and shots per pub are confirmed.
   These circuits are not part of the analysis. The live test passes if: tags verified; counts as expected;
   each of the 3 pairs has raw value within 0.15 of its exact value; the state-0000 assignment circuit returns
   all-zeros with frequency above 0.85; and the projected cost of the real batch is at most 360 s (6 minutes).
   Projection: `P = 3 + 856 r` seconds, where 856 is the real batch in units of 1024 shots
   (`(600 x 1024 + 32 x 8192) / 1024`), `r = max(0.285, (u_am - u_pairs) / 5)` seconds per 1024 shots, `u_pairs`
   and `u_am` the usage in seconds reported for the two live jobs, 5 = (8192 - 3072) / 1024, and 0.285 the rate
   measured over the 15 main jobs. If `P` exceeds 360 s the batch is not submitted.
   If the live test passes, the real batch is submitted.
4. The usage limit of every saved account and the recent jobs on the chosen account are checked before submission; the projected cost is recorded before the real batch is submitted.
5. The check output contains no credentials or account identifiers. Every job carries tags for project, window, arm and pair
   range, and a job mapping file is written automatically after each submission.

## 9. Scope of the result

Supported at most: whether a full 16 x 16 readout correction reduces the deviation of ZZ kernel entries at
angle scale 0.05, for 200 stratified training pairs, one backend, one session, one qubit layout, 1024 shots.
Not supported: any statement about gate-error mitigation (dynamical decoupling, twirling, ZNE, PEC), other
kernels or datasets, test-set entries, other backends or dates, or classification accuracy.

## 10. Files

Design: `PREREGISTRATION.md`, `01_select_pairs.py`, `01_select_pairs_output.txt`, `pilot_pairs.csv`.
Run: `pilot_common.py` (helpers), `00_preflight_quota.py`, `02_compile_check.py`, `03_run_pilot.py` (live test, batch); outputs `02_compile_check_output.txt`,
`live_test_result.txt`, `job_mapping_pilot.json`, `raw_counts_*.json`.
Analysis: `04_analyze_pilot.py` (output `04_analyze_pilot_output.txt`, `pilot_results.json`, `pilot_deviation_vs_exact.png`), `05_verify_independent.py` (output `05_verify_independent_output.txt`).

## 11. Deviations log

Amendment 1, 2026-10-04, committed before any job was submitted: assignment-matrix measurement split into 8,192
shots per state before and 8,192 after the replicates (same total shots and cost), pooled matrix primary, drift
check added, bootstrap of the calibration adapted to the two halves, live test extended by one 8,192-shot
assignment circuit with a stated projection rule, execution order and pub ranges fixed (632 pubs), the
assignment circuits' shot count in `pilot_common.py` set to 8,192 per set.
