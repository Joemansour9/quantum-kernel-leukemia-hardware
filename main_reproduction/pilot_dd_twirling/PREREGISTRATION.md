# Pilot study 2: dynamical decoupling and gate twirling on the ZZ hardware kernel (pre-registration)

Registered 2026-10-05, before any job for this pilot was submitted.
Status: supplement. It does not change the main matrices, the readout pilot (`../pilot_mitigation/`), the existing numbers, tables or figures.

## 0. Notes

* Two read-only service calls were made while checking the Sampler options (connecting to the account and fetching the `ibm_marrakesh` backend
  object, to validate four option sets client-side). They created no job and used no QPU time.
* The sampling options of qiskit-ibm-runtime 0.47.0 were read from the installed source (section 2).

## 1. Question

Do dynamical decoupling (DD) or gate twirling, set as Sampler options, change the deviation of the measured all-zeros
frequency of the ZZ kernel circuit from the exact kernel value, with no readout correction?

## 2. What the installed software does

* `default_shots` and DD: DD inserts pulses into idle windows and does not change shots.
* Twirling: `num_randomizations` and `shots_per_randomization` default to `"auto"`; with both auto,
  `shots_per_randomization = max(64, ceil(shots / 32))` and `num_randomizations = ceil(shots / shots_per_randomization)`
  (64 and 16 at 1024 shots). The product takes precedence over `default_shots`; shots set on the pub are always obeyed;
  a result is truncated to the pub shots if the product is larger. Both are set explicitly here (16 x 64 = 1024).
* Returned counts: the randomization axis is flattened, so a twirled result has the same shape as an untwirled one
  (1024 shots per pub). The split by randomization is not returned.
* Options are applied by the service; the submitted ISA circuit is unchanged by them. The executed circuit differs
  (twirling adds random Paulis around each CZ, DD adds pulses in idle windows) and is not returned.
* Local testing mode ignores DD and twirling, so they cannot be tested offline.

## 3. Design

**Pairs and circuits.** The same 200 pairs as the readout pilot (`pilot_pairs.csv`, byte-identical copy, SHA-256 starts
`ba2ff88b99b65dc0`), the same compiled circuit as the main run and the readout pilot: `ZZFeatureMap(4, reps=1, linear)` composed with its
inverse, `generate_preset_pass_manager(optimization_level=1, backend=ibm_marrakesh, initial_layout=[0, 1, 2, 3])`, 10 CZ, depth 73,
physical qubits 0 to 3. Angle scale 0.05. 1024 shots per pub, set explicitly on every pub. Pair order as in the file.

**Arms and options** (all arms set every option below explicitly, and `default_shots = 1024`):

| arm | label | `dynamical_decoupling` | `twirling` |
|---|---|---|---|
| baseline | `base` | `enable=False` | `enable_gates=False`, `enable_measure=False` |
| DD | `dd` | `enable=True`, `sequence_type="XpXm"` | `enable_gates=False`, `enable_measure=False` |
| gate twirling | `tw` | `enable=False` | `enable_gates=True`, `enable_measure=False`, `num_randomizations=16`, `shots_per_randomization=64` |
| both | `ddtw` | `enable=True`, `sequence_type="XpXm"` | as `tw` |

Other DD and twirling suboptions stay at their defaults. Measurement twirling is off in every arm. No readout mitigation or
other option is set.

**Jobs.** Two replicates of each arm, one job per arm and replicate (200 pubs each, 8 jobs), in this interleaved order:
`base-1, dd-1, tw-1, ddtw-1, base-2, dd-2, tw-2, ddtw-2`. Each job is submitted only after the previous one has returned and passed
verification (section 8), so a failed check stops the run. Optional overlay jobs (readout assignment matrix under baseline options,
16 circuits x 8192 shots, qubits 0 to 3): `am1` before the first arm job and `am2` after the last.

**Tags** (every job): `project7-pilotddtw-personal-wP2-<arm>-r<replicate>-pairs0-200`; overlay `...-am1`, `...-am2`;
live test `...-live-<arm>`; positive control `...-pc-ddoff`, `...-pc-ddon`. The job ID is written to `job_mapping_ddtw.json`
right after each job is created; raw counts are written to disk immediately on retrieval, before any analysis.

**Account:** the open-plan account labelled `personal`.

**Calibration.** The calibration timestamp in effect is recorded for every job. If it changes during the run, the affected jobs are
marked, and every quantity of section 4 is also reported within each calibration separately (the decision rule is applied within a
calibration only if it holds both replicates of the baseline and of the treatment; otherwise it is reported descriptively).

## 4. Quantities and decision rule (fixed in advance)

Notation: pair k, exact kernel value `e_k`, raw all-zeros frequency `x` (no readout correction). MAD = mean over the 200 pairs of
`|x - e_k|`. For arm `a` and replicate i: `MAD_a,i`; `MAD_base` = mean of the two baseline replicates.

**Primary metric:** MAD of the raw all-zeros frequency.

For each treatment arm `a` in {dd, tw, ddtw}: reduction in replicate i `R_i = MAD_base - MAD_a,i`; mean reduction `Rbar = (R_1 + R_2) / 2`;
spread = sample standard deviation (n - 1) of `R_1, R_2`; `SE` = bootstrap standard error of `Rbar` (section 5).

**A treatment counts as reducing the deviation only if all three hold:**
1. `R_1 > 0` and `R_2 > 0` (its MAD is below the baseline mean MAD in both replicates);
2. `Rbar > 2 SE`;
3. `Rbar > spread`.

**Increases:** `R_1 < 0` and `R_2 < 0`, `|Rbar| > 2 SE` and `|Rbar| > spread`. Otherwise: no resolved difference.
All three arms are reported with `Rbar`, `SE`, a 95 % percentile interval, the per-replicate `R_i` and the classification,
regardless of outcome. Three comparisons are made against one baseline and are not corrected for multiplicity.

**Secondary (no decision role):** mean signed deviation per arm and replicate; the per-bin profile (8 exact-kernel bins, 25 pairs each),
with the highest-similarity bin (bin 7, exact value 0.87 to 0.97) reported separately; replicate scatter per arm (entry-wise mean
`|x_1 - x_2|` over the 200 pairs, with bootstrap SE) against the analytic two-sample sampling reference for these pairs, computed from the
exact binomial distribution with `p = e_k`: 0.01417 (the value of the readout pilot for the same pairs). An arm whose entry-wise scatter is above the reference by more than
2 bootstrap SE is flagged as adding variance; an arm below it is described as such. Optional overlay: the pooled assignment matrix
(`am1` + `am2`, direct inversion as in the readout pilot) applied to the raw counts of every arm, reported as corrected MAD per arm.

## 5. Bootstrap

B = 5,000 resamples, `numpy.random.default_rng(11)`; in each resample the 200 pair indices are drawn with replacement, the same indices for all
arms and replicates (paired), and every statistic of section 4 is recomputed. `SE` is the standard deviation over the resamples.

## 6. Resolution of the design (computed before any job; `01_resolution.py`, output in `01_resolution_output.txt`)

From the saved raw counts of the three identical replicates of the readout pilot (independent sampling noise): the standard error of
one replicate's MAD from sampling alone is `s = 0.00092`; for two baseline against two treatment replicates `SE(Rbar) = s`, and the
pair-bootstrap emulation of a null comparison (scaled to this design) gives 0.00093. The expected `SE(Rbar)` of this design is **0.00093**
(the standard error of 0.0005 in the readout pilot refers to a comparison of raw and corrected values of the same counts, which contains no independent sampling noise).
**Smallest reduction that satisfies criterion 2: 2 x 0.00093 = 0.00185** (mean absolute deviation units; about 5 % of the MAD of the saved replicates, 0.0344).
Under no difference the expected spread of the two reductions is about 0.0007, below that threshold. These values include sampling
noise only; any additional variance in the new session (drift, twirling) would enlarge the observed `SE`, and the decision rule uses the observed `SE`.

## 7. Positive control for DD (run once before the batch)

Purpose: to show that the DD option changes execution, independently of the kernel circuit.
Circuit: physical qubit 2 (the qubit with consistently low readout error and one of the two longest T2 in the calibration of 2026-10-04: T2 = 158 µs, T1 = 351 µs),
`sx`, a delay of tau, `sx`, measure; compiled with the same pass manager (`initial_layout=[2]`); tau = 20, 50 and 100 µs, rounded to the
backend's delay granularity (the durations used are recorded). 4096 shots per circuit. Two jobs with the same three pubs:
`pc-ddoff` (DD and twirling disabled explicitly) and `pc-ddon` (DD enabled, XpXm, twirling disabled explicitly).
Reference without decoherence: `sx` followed by `sx` is an X gate, so P(1) = 1.
DD-off expectation: `P(1) = 1/2 (1 + A cos(phi))`, where the amplitude `A` is at most `exp(-tau / T2)` with T2 the echo T2 of qubit 2 in the calibration in effect
(Ramsey dephasing is not slower than the echo T2): with T2 = 158 µs, `A <= 0.88, 0.73, 0.53` for the three delays, so DD-off P(1) lies in
[0.06, 0.94], [0.14, 0.86], [0.23, 0.77]. The phase `phi` is set by static detuning, which the XpXm echo cancels.
**Pass criterion:** at one or more delays `P_on(1) - P_off(1) > max(0.05, 3 SE_diff)`, with `SE_diff = sqrt(P_on(1 - P_on)/4096 + P_off(1 - P_off)/4096)`,
and at no delay `P_on(1) < P_off(1) - 3 SE_diff`. If no delay meets the first condition the control is reported as uninformative (DD application not
confirmed by the control); if a delay violates the second, as DD behaving opposite to an echo. The control result is recorded before the batch is submitted, and the
DD arms are reported together with the control outcome.

## 8. Checks before and during the run (acceptance criteria)

1. Compiled pilot circuit as in the readout pilot: 10 CZ, depth 73, gate counts `{cz: 10, measure: 4, rz: 70, sx: 28}`, qubits 0 to 3; noiseless all-zeros probability of the
   compiled circuit equal to the exact kernel value for at least five pairs spanning the bins (to 1e-9). The control circuits compile to one `delay` on qubit 2 and two `sx`.
2. Live test, same code as the batch, one job per arm with 10 pairs (exact-value ranks `numpy.linspace(0, 199, 10).astype(int)`), 1024 shots, plus the two control jobs.
   Ten pairs instead of three so that the cost per pub can be measured above the roughly 3 s billed per job.
3. For every job (live test and batch), after re-fetching: the tag is as intended; `job.inputs["options"]` echoes the intended options of its arm (section 3);
   the pub count and shots per pub (1024) match; every result holds 1024 shots per pub; the circuit in the job inputs has 10 CZ, depth 73, qubits 0 to 3.
   For twirled arms the result metadata (`metadata["execution"]["execution_spans"]`) must hold twirled spans (`TwirledSliceSpan` or `TwirledSliceSpanV2`).
   **If a twirled arm returns plain spans, the run stops.** For untwirled arms the spans are reported and must not be twirled.
4. Live-test sanity: every raw value within 0.15 of its exact value.
5. The usage limit of every saved account and the recent jobs on the chosen account are checked before submission; the check output contains no credentials or identifiers.
6. Cost: from the live test, `c_arm = max(0.285, (u_arm - 3) / 10)` seconds per pub (`u_arm` = usage in seconds of that arm's 10-pub job, 3 s = job overhead,
   0.285 = rate of the 15 main jobs). Projection `P = sum over the 8 arm jobs of (3 + 200 c_arm)`, plus `2 x (3 + 36.5)` s for the optional overlay jobs.
   If `P` exceeds 900 s (15 minutes) the batch is not submitted. The projected cost is recorded before the batch is submitted.

## 9. Additional reporting (no decision role)

Calibration for each job; the per-bin figure of deviation against exact kernel value for each arm (`pilot_ddtw_deviation_vs_exact.png`); an independent verification script that
recomputes every reported number from the raw counts and re-fetches the counts from the service.

## 10. Scope

Supported at most: whether these two Sampler options change the raw deviation of 200 stratified ZZ-kernel entries at angle scale 0.05, on one backend, one qubit layout, in one session,
at 1024 shots. **A null or ambiguous result does not show that gate or decoherence error is not the cause of the deviation. It shows only that these two options, with these settings, did not recover it.**
Not supported: other mitigation methods (ZNE, PEC), measurement twirling, other DD sequences, other kernels or datasets, other backends or dates, classification accuracy.

## 11. Files

Design: `PREREGISTRATION.md`, `01_resolution.py`, `01_resolution_output.txt`, `resolution.json`, `pilot_pairs.csv`.
Run: `ddtw_common.py` (helpers), `00_preflight_quota.py`, `02_compile_check.py`, `03_run_pilot.py` (live test, control, batch); outputs `02_compile_check_output.txt`, `live_test_result.txt`, `job_mapping_ddtw.json`, `raw_counts_*.json`.
Analysis: `04_analyze_pilot.py` (output `04_analyze_pilot_output.txt`, `pilot_ddtw_results.json`, `pilot_ddtw_deviation_vs_exact.png`), `05_verify_independent.py` (output `05_verify_independent_output.txt`).

## 12. Deviations log

2026-10-05, before the batch was submitted: the run script stops before submitting any job once the cumulative QPU time of this pilot (live test included, 32 s at that point)
reaches 900 s; the optional assignment-matrix overlay jobs were included in the batch (descriptive only). No change to the design, the decision rule or the analysis.
