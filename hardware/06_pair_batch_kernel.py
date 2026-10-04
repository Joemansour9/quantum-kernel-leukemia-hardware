"""
Step 6 - Resumable, pair-indexed hardware kernel computation.

Computes the full 54-train x 18-test kernel (1,431 train-train pairs +
972 train-test pairs = 2,403 total) in batches, sized to fit whatever
quota remains right now, logging each completed (i, j) pair to
completed_pairs.txt so a later invocation (e.g. in the next quota window) can
resume where the previous one stopped without recomputing anything.

If kernel matrices from a small earlier pilot run (K_train_hardware_pilot.npy,
K_test_hardware_pilot.npy) are present and completed_pairs.txt is empty, the
corresponding pairs are seeded from them; otherwise the run starts empty. Those
files are not part of this deposit: all 2,403 pairs in completed_pairs.txt come
from the jobs listed in job_pair_mapping.json.

Calibration: pairs computed in different invocations may be computed under
different backend calibration snapshots, so the assembled matrix is not a
single-calibration measurement (see calibration_regimes_audit.py).

Usage:
    python3 06_pair_batch_kernel.py --plan --target-seconds 370
        # Show batch size/estimate for the next chunk, do not submit.
    python3 06_pair_batch_kernel.py --submit --target-seconds 370
        # Submit that batch for real, log results, print new totals.
    python3 06_pair_batch_kernel.py --status
        # Show how many pairs are done / remaining, no API calls.
"""
import os
import csv
import argparse
import numpy as np
from sklearn.model_selection import train_test_split

from qiskit.circuit.library import ZZFeatureMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_machine_learning.state_fidelities import ComputeUncompute

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_DIR = os.path.join(os.path.dirname(DATA_DIR), "main_reproduction")
ANGLE_SCALE = float(open(f"{MAIN_DIR}/chosen_angle_scale.txt").read().strip())
COMPLETED_FILE = f"{DATA_DIR}/completed_pairs.txt"
SECONDS_PER_CIRCUIT = 0.33  # empirical estimate from a 75-circuit run (~25 s)

PILOT_FRAC = 0.2
PILOT_SEED = 0


def load_data():
    X_train = np.load(f"{MAIN_DIR}/X_train.npy") * ANGLE_SCALE
    X_test = np.load(f"{MAIN_DIR}/X_test.npy") * ANGLE_SCALE
    y_train = np.load(f"{MAIN_DIR}/y_train.npy")
    y_test = np.load(f"{MAIN_DIR}/y_test.npy")
    return X_train, X_test, y_train, y_test


def pilot_indices(y_train, y_test):
    """Reconstruct exactly which train/test indices the pilot run used,
    by replaying the same train_test_split call on the index arrays."""
    train_idx_all = np.arange(len(y_train))
    test_idx_all = np.arange(len(y_test))
    pilot_train_idx, _ = train_test_split(
        train_idx_all, train_size=PILOT_FRAC, stratify=y_train, random_state=PILOT_SEED)
    pilot_test_idx, _ = train_test_split(
        test_idx_all, train_size=PILOT_FRAC, stratify=y_test, random_state=PILOT_SEED)
    return set(pilot_train_idx.tolist()), set(pilot_test_idx.tolist())


def full_pair_list(n_train, n_test):
    pairs = []
    for i in range(n_train):
        for j in range(i + 1, n_train):
            pairs.append(("train_train", i, j))
    for i in range(n_train):
        for j in range(n_test):
            pairs.append(("train_test", i, j))
    return pairs


def load_completed():
    """Returns dict {(type,i,j): kernel_value}."""
    done = {}
    if os.path.exists(COMPLETED_FILE):
        with open(COMPLETED_FILE, newline="") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                t, i, j, val = row
                done[(t, int(i), int(j))] = float(val)
    return done


def append_completed(rows):
    write_header = not os.path.exists(COMPLETED_FILE)
    with open(COMPLETED_FILE, "a", newline="") as f:
        w = csv.writer(f)
        for t, i, j, val in rows:
            w.writerow([t, i, j, val])


def backfill_pilot_if_needed(done, pilot_train_idx, pilot_test_idx):
    """Seed completed_pairs.txt with the 75 pairs the pilot already computed,
    using the saved pilot kernel matrices, so they aren't resubmitted."""
    already_have_pilot = any(k[0] == "train_train" for k in done) or len(done) > 0
    if already_have_pilot:
        return done  # assume backfill already happened or resume already has data

    K_train_pilot_path = f"{DATA_DIR}/K_train_hardware_pilot.npy"
    K_test_pilot_path = f"{DATA_DIR}/K_test_hardware_pilot.npy"
    if not (os.path.exists(K_train_pilot_path) and os.path.exists(K_test_pilot_path)):
        print("No pilot kernel files found to backfill -- starting from empty.")
        return done

    K_train_pilot = np.load(K_train_pilot_path)  # shape (10, 10)
    K_test_pilot = np.load(K_test_pilot_path)    # shape (3, 10) -- x_vec=X_test, y_vec=X_train

    pilot_train_sorted = sorted(pilot_train_idx)
    pilot_test_sorted = sorted(pilot_test_idx)

    rows = []
    for a in range(len(pilot_train_sorted)):
        for b in range(a + 1, len(pilot_train_sorted)):
            i, j = pilot_train_sorted[a], pilot_train_sorted[b]
            rows.append(("train_train", i, j, float(K_train_pilot[a, b])))
    # K_test_pilot was evaluate(x_vec=X_test_pilot, y_vec=X_train_pilot) -> shape (n_test_pilot, n_train_pilot)
    for a, j in enumerate(pilot_test_sorted):       # test index (row)
        for b, i in enumerate(pilot_train_sorted):  # train index (col)
            rows.append(("train_test", i, j, float(K_test_pilot[a, b])))

    append_completed(rows)
    print(f"Backfilled {len(rows)} pairs already computed by the pilot run into "
          f"{COMPLETED_FILE}.")
    for t, i, j, val in rows:
        done[(t, i, j)] = val
    return done


def get_service(account_name=None):
    if account_name:
        return QiskitRuntimeService(name=account_name)
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if token:
        return QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    return QiskitRuntimeService(channel="ibm_quantum_platform")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="ibm_marrakesh")
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--target-seconds", type=float, default=370,
                         help="Roughly how much QPU time to spend on the next batch.")
    parser.add_argument("--plan", action="store_true", help="Print batch plan, do not submit")
    parser.add_argument("--submit", action="store_true", help="Actually submit the batch")
    parser.add_argument("--status", action="store_true", help="Just print progress, no API calls")
    parser.add_argument("--window", type=int, required=False,
                         help="Quota-window number (e.g. 2 for the next 28-day window after "
                              "this project's first session). Required with --submit -- every "
                              "real job must be tagged with window + pair range + block type.")
    parser.add_argument("--account", type=str, required=False,
                         help="Saved account name to use (e.g. 'personal', 'default-ibm-cloud'). "
                              "Defaults to the ibm_quantum_platform default account if omitted.")
    args = parser.parse_args()

    if args.submit and args.window is None:
        raise SystemExit("--window is required with --submit (e.g. --window 2) so the job "
                          "can be tagged with window number + pair range + block type. See "
                          "so that every job is traceable to its window, pair range and block type.")

    X_train, X_test, y_train, y_test = load_data()
    n_train, n_test = len(X_train), len(X_test)
    n_qubits = X_train.shape[1]

    pilot_train_idx, pilot_test_idx = pilot_indices(y_train, y_test)
    all_pairs = full_pair_list(n_train, n_test)
    done = load_completed()
    done = backfill_pilot_if_needed(done, pilot_train_idx, pilot_test_idx)

    remaining = [p for p in all_pairs if (p[0], p[1], p[2]) not in done]

    print(f"=== Status ===")
    print(f"Total pairs: {len(all_pairs)}  Completed: {len(done)}  Remaining: {len(remaining)}")

    if args.status:
        return

    target_circuits = min(len(remaining), max(1, round(args.target_seconds / SECONDS_PER_CIRCUIT)))
    batch = remaining[:target_circuits]
    est_seconds = len(batch) * SECONDS_PER_CIRCUIT

    print(f"\n=== Next batch plan ===")
    print(f"Batch size: {len(batch)} circuits")
    print(f"Estimated QPU time: ~{est_seconds:.0f}s (at {SECONDS_PER_CIRCUIT}s/circuit observed from pilot)")
    print(f"Shots per circuit: {args.shots}  Total shots: {len(batch) * args.shots:,}")
    print(f"Backend: {args.backend}")

    if not args.submit:
        print("\nPlan only -- rerun with --submit to actually send this batch.")
        return

    confirm = input(f"\nSubmit this batch of {len(batch)} circuits (~{est_seconds:.0f}s) to "
                     f"{args.backend}? [y/N]: ")
    if confirm.lower() != "y":
        print("Aborted.")
        return

    service = get_service(args.account)
    print(f"\nUsing account: {args.account or '(default ibm_quantum_platform account)'}")
    print("Quota before batch:", service.usage())

    backend = service.backend(args.backend)
    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=1, entanglement="linear")
    pass_manager = generate_preset_pass_manager(optimization_level=1, backend=backend)
    sampler = Sampler(mode=backend)
    sampler.options.default_shots = args.shots

    block_types = sorted(set(t for t, i, j in batch))
    block_type_tag = block_types[0] if len(block_types) == 1 else "mixed"
    pair_start, pair_end = len(done), len(done) + len(batch)
    account_tag = (args.account or "default").replace("-", "_")
    job_tag = f"project7-{account_tag}-w{args.window}-{block_type_tag}-pairs{pair_start}-{pair_end}"
    sampler.options.environment.job_tags = [job_tag]

    # ComputeUncompute.run() wraps the backend job (from sampler.run()) inside a generic
    # AlgorithmJob/PrimitiveJob whose own .job_id() is a locally generated UUID, not the
    # backend job ID. Wrap sampler.run() to capture the backend job object as it is created.
    captured_jobs = []
    _orig_sampler_run = sampler.run
    def _capturing_run(*args, **kwargs):
        real_job = _orig_sampler_run(*args, **kwargs)
        captured_jobs.append(real_job)
        return real_job
    sampler.run = _capturing_run

    fidelity = ComputeUncompute(sampler=sampler, pass_manager=pass_manager)

    circuits_1 = [feature_map] * len(batch)
    circuits_2 = [feature_map] * len(batch)
    values_1 = []
    values_2 = []
    for t, i, j in batch:
        if t == "train_train":
            values_1.append(X_train[i])
            values_2.append(X_train[j])
        else:  # train_test: i=train idx, j=test idx
            values_1.append(X_train[i])
            values_2.append(X_test[j])

    print(f"Submitting batch of {len(batch)} circuits with tag '{job_tag}'...")
    job = fidelity.run(circuits_1, circuits_2, values_1, values_2)

    if not captured_jobs:
        print("WARNING: could not capture the real backend job -- tag verification "
              "skipped, but proceeding to fetch results (the AlgorithmJob wrapper "
              "still resolves them correctly regardless of this).")
        real_job_id = None
    else:
        real_job = captured_jobs[0]
        real_job_id = real_job.job_id()
        print(f"Real backend job ID: {real_job_id}")
        # Verify the tag by re-fetching the job from the service rather than relying on the
        # local job object's cached state. A verification problem must not prevent the
        # results below from being collected.
        try:
            fetched = service.job(real_job_id)
            if fetched.tags != [job_tag]:
                print(f"WARNING: tag verification failed. Expected {[job_tag]}, "
                      f"service reports {fetched.tags} for job {real_job_id}.")
            else:
                print(f"Tag verified on job {real_job_id}: {fetched.tags}")
        except Exception as exc:
            print(f"WARNING: tag verification raised {type(exc).__name__}: {exc} -- "
                  f"continuing to fetch results anyway.")

    result = job.result()
    fidelities = result.fidelities

    rows = [(t, i, j, float(f)) for (t, i, j), f in zip(batch, fidelities)]
    append_completed(rows)

    done_after = len(done) + len(rows)
    print(f"\nBatch complete. {len(rows)} pairs computed and logged to {COMPLETED_FILE}.")
    print(f"Total completed: {done_after} / {len(all_pairs)}  "
          f"Remaining: {len(all_pairs) - done_after}")
    print(f"Real job ID: {real_job_id}  Tag: {job_tag}")

    print("\nQuota after batch:", service.usage())


if __name__ == "__main__":
    main()
