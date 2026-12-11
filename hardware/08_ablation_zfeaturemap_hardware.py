"""
Step 8 - Real-hardware ZFeatureMap (no entanglement) train-train kernel, for the
entanglement ablation against the already-collected real ZZFeatureMap kernel
(K_train_hardware_full.npy). Train-train pairs only: C(54,2) = 1,431.

Resumable like 06_pair_batch_kernel.py. Results go to
completed_pairs_zfeaturemap_ablation.txt (csv: type,i,j,kernel_value); every job
is recorded in job_mapping_zfeaturemap_ablation.json automatically.

Every submitted job is tagged
    project7-ablation-zfm-{account}-w{window}-train_train-pairs{start}-{end}
and the tag is verified by re-fetching the job from the service.

Usage:
    python 08_ablation_zfeaturemap_hardware.py --status
    python 08_ablation_zfeaturemap_hardware.py --plan   --n-circuits N
    python 08_ablation_zfeaturemap_hardware.py --submit --n-circuits N --window 3 --account <name>
"""
import os
import csv
import json
import argparse
import numpy as np

from qiskit.circuit.library import ZFeatureMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_machine_learning.state_fidelities import ComputeUncompute

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_DIR = os.path.join(os.path.dirname(DATA_DIR), "main_reproduction")
ANGLE_SCALE = float(open(f"{MAIN_DIR}/chosen_angle_scale.txt").read().strip())
COMPLETED_FILE = f"{DATA_DIR}/completed_pairs_zfeaturemap_ablation.txt"
MAPPING_FILE = f"{DATA_DIR}/job_mapping_zfeaturemap_ablation.json"
SECONDS_PER_CIRCUIT = 0.285  # seconds per circuit, measured over batches of 100+ circuits


def train_train_pairs(n_train):
    return [("train_train", i, j) for i in range(n_train) for j in range(i + 1, n_train)]


def load_completed():
    done = {}
    if os.path.exists(COMPLETED_FILE):
        with open(COMPLETED_FILE, newline="") as f:
            for row in csv.reader(f):
                if row:
                    t, i, j, val = row
                    done[(t, int(i), int(j))] = float(val)
    return done


def append_completed(rows):
    with open(COMPLETED_FILE, "a", newline="") as f:
        w = csv.writer(f)
        for t, i, j, val in rows:
            w.writerow([t, i, j, val])


def append_mapping(entry):
    data = {"experiment": "ZFeatureMap (no entanglement) train-train kernel on real hardware, "
                          "entanglement ablation vs K_train_hardware_full.npy",
            "feature_map": "ZFeatureMap(reps=1)", "angle_scale": ANGLE_SCALE, "jobs": []}
    if os.path.exists(MAPPING_FILE):
        data = json.load(open(MAPPING_FILE))
    data["jobs"].append(entry)
    json.dump(data, open(MAPPING_FILE, "w"), indent=2)


def get_service(account_name):
    return QiskitRuntimeService(name=account_name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="ibm_marrakesh")
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--n-circuits", type=int, help="Number of circuits (pairs) in this batch.")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--submit", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--window", type=int, help="Required with --submit; part of the job tag.")
    p.add_argument("--account", type=str, help="Saved account name. Required with --submit.")
    args = p.parse_args()

    if args.submit and (args.window is None or not args.account):
        raise SystemExit("--window and --account are both required with --submit so the job "
                         "tag unambiguously records which account/window it ran on.")

    X_train = np.load(f"{MAIN_DIR}/X_train.npy") * ANGLE_SCALE
    n_train, n_qubits = X_train.shape
    all_pairs = train_train_pairs(n_train)
    done = load_completed()
    remaining = [p_ for p_ in all_pairs if p_ not in done]

    print(f"Total pairs: {len(all_pairs)}  Completed: {len(done)}  Remaining: {len(remaining)}")
    if args.status:
        return
    if not args.n_circuits:
        raise SystemExit("--n-circuits is required for --plan/--submit")

    batch = remaining[:args.n_circuits]
    est = len(batch) * SECONDS_PER_CIRCUIT
    print(f"Batch: {len(batch)} circuits, est ~{est:.0f}s at {SECONDS_PER_CIRCUIT}s/circuit, "
          f"{args.shots} shots, backend {args.backend}")
    if not args.submit:
        print("Plan only -- rerun with --submit.")
        return

    confirm = input(f"Submit {len(batch)} circuits (~{est:.0f}s) on {args.account}? [y/N]: ")
    if confirm.lower() != "y":
        print("Aborted.")
        return

    service = get_service(args.account)
    print("Quota before:", service.usage())
    backend = service.backend(args.backend)
    feature_map = ZFeatureMap(feature_dimension=n_qubits, reps=1)
    pass_manager = generate_preset_pass_manager(optimization_level=1, backend=backend)
    sampler = Sampler(mode=backend)
    sampler.options.default_shots = args.shots

    pair_start, pair_end = len(done), len(done) + len(batch)
    account_tag = args.account.replace("-", "_")
    job_tag = (f"project7-ablation-zfm-{account_tag}-w{args.window}-"
               f"train_train-pairs{pair_start}-{pair_end}")
    sampler.options.environment.job_tags = [job_tag]

    captured = []
    _orig = sampler.run
    def _capturing_run(*a, **k):
        j = _orig(*a, **k)
        captured.append(j)
        return j
    sampler.run = _capturing_run

    fidelity = ComputeUncompute(sampler=sampler, pass_manager=pass_manager)
    values_1 = [X_train[i] for _, i, j in batch]
    values_2 = [X_train[j] for _, i, j in batch]

    print(f"Submitting with tag '{job_tag}'...")
    job = fidelity.run([feature_map] * len(batch), [feature_map] * len(batch), values_1, values_2)

    real_job_id, tag_verified = None, False
    if not captured:
        print("WARNING: could not capture the real backend job -- tag NOT verified.")
    else:
        real_job_id = captured[0].job_id()
        print(f"Real backend job ID: {real_job_id}")
        try:
            fetched = service.job(real_job_id)
            if fetched.tags == [job_tag]:
                tag_verified = True
                print(f"Tag verified: {fetched.tags}")
            else:
                print(f"WARNING: tag mismatch. Expected {[job_tag]}, got {fetched.tags}. "
                      f"Attempting update_tags...")
                fetched.update_tags([job_tag])
                tag_verified = service.job(real_job_id).tags == [job_tag]
                print(f"Tag after update_tags verified: {tag_verified}")
        except Exception as exc:
            print(f"WARNING: tag verification raised {type(exc).__name__}: {exc}")

    result = job.result()
    rows = [(t, i, j, float(f)) for (t, i, j), f in zip(batch, result.fidelities)]
    append_completed(rows)

    usage_after = service.usage()
    append_mapping({
        "job_id": real_job_id, "account": args.account, "tag": job_tag,
        "tag_verified": tag_verified, "n_circuits": len(batch),
        "completed_pairs_rows": [pair_start, pair_end],
        "backend": args.backend, "shots": args.shots,
        "script": f"08_ablation_zfeaturemap_hardware.py --submit --n-circuits {args.n_circuits} "
                  f"--window {args.window} --account {args.account}",
        "quota_after": {"consumed": usage_after.get("usage_consumed_seconds"),
                        "remaining": usage_after.get("usage_remaining_seconds")},
    })

    print(f"\nBatch complete: {len(rows)} pairs logged. Total {len(done) + len(rows)}/{len(all_pairs)}")
    print(f"Job {real_job_id}  Tag {job_tag}  verified={tag_verified}")
    print("Quota after:", usage_after)


if __name__ == "__main__":
    main()
