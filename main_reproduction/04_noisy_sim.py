"""
Step 4 - Noisy simulation: build an Aer noise model from an IBM backend's calibration
data (ibm_marrakesh by default) and run the final kernel configuration
(ZZFeatureMap, reps=1, linear entanglement, angle scale from chosen_angle_scale.txt)
through the noisy simulator, 1024 shots per kernel entry. The sampled kernel is used as measured
(no positive-semi-definiteness projection), the same treatment as the hardware kernel; the sampled
training matrix is therefore not exactly positive semi-definite.

No real-hardware time is used; a pull needs only IBM Quantum API calls.

Modes:
  python 04_noisy_sim.py --backend ibm_marrakesh
      Pulls the live calibration, builds the noise model, and SAVES it to
      ../hardware/calibration/noise_model_04_<local date>.pkl (pickled NoiseModel; load only
      files you created) plus noise_model_04_<local date>_meta.json (backend, calibration
      timestamp, pull time, coupling map, basis gates) so the run can be repeated exactly.
  python 04_noisy_sim.py --noise-model-file ../hardware/calibration/noise_model_04_<date>.pkl
      Rebuilds the identical noisy simulator from those files; no IBM access needed.

Authentication (pull mode): IBM_QUANTUM_TOKEN environment variable, or a saved account
(QiskitRuntimeService.save_account(...)). Never hardcode a token.
"""
import os
import json
import pickle
import argparse
from datetime import datetime
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

from qiskit.circuit.library import ZZFeatureMap
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CAL_DIR = os.path.join(os.path.dirname(DATA_DIR), "hardware", "calibration")
ANGLE_SCALE = float(open(f"{DATA_DIR}/chosen_angle_scale.txt").read().strip())
SHOTS = 1024
SIM_SEED = 12345


def pull_noise_model(backend_name):
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if token:
        service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    else:
        try:
            service = QiskitRuntimeService(channel="ibm_quantum_platform")
        except Exception as exc:
            raise SystemExit("No IBM_QUANTUM_TOKEN set and no saved account found.") from exc
    backend = service.backend(backend_name)
    print(f"Pulling live calibration from {backend.name} ({backend.num_qubits} qubits)")
    nm = NoiseModel.from_backend(backend)
    now = datetime.now().astimezone()
    meta = {
        "backend": backend.name,
        "num_qubits": backend.num_qubits,
        "calibration_last_update": str(backend.properties().last_update_date),
        "pulled_at_local": now.isoformat(),
        "coupling_map": [list(e) for e in backend.coupling_map.get_edges()],
        "basis_gates": list(nm.basis_gates),
    }
    os.makedirs(CAL_DIR, exist_ok=True)
    stem = os.path.join(CAL_DIR, f"noise_model_04_{now.date().isoformat()}")
    pickle.dump(nm, open(stem + ".pkl", "wb"))
    json.dump(meta, open(stem + "_meta.json", "w"), indent=1)
    print(f"Saved noise model and calibration metadata: {stem}.pkl / _meta.json")
    return nm, CouplingMap(meta["coupling_map"]), meta["basis_gates"], meta


def load_noise_model(path):
    meta = json.load(open(path.replace(".pkl", "_meta.json")))
    print(f"Loaded saved noise model: backend={meta['backend']} calibration_last_update="
          f"{meta['calibration_last_update']} pulled_at={meta['pulled_at_local']}")
    return pickle.load(open(path, "rb")), CouplingMap(meta["coupling_map"]), meta["basis_gates"], meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="ibm_marrakesh")
    parser.add_argument("--noise-model-file", default=None)
    parser.add_argument("--out-suffix", default="", help="suffix for saved kernel files (reproducibility checks)")
    args = parser.parse_args()

    if args.noise_model_file:
        noise_model, coupling, basis, meta = load_noise_model(args.noise_model_file)
    else:
        noise_model, coupling, basis, meta = pull_noise_model(args.backend)

    noisy_sim = AerSimulator(noise_model=noise_model, coupling_map=coupling, basis_gates=basis)

    X_train = np.load(f"{DATA_DIR}/X_train.npy") * ANGLE_SCALE
    X_test = np.load(f"{DATA_DIR}/X_test.npy") * ANGLE_SCALE
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    n_qubits = X_train.shape[1]

    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=1, entanglement="linear")

    # SamplerV2 requires ISA (transpiled) circuits, even for a local AerSimulator.
    pass_manager = generate_preset_pass_manager(optimization_level=1, backend=noisy_sim)
    sampler = Sampler(mode=noisy_sim)
    sampler.options.default_shots = SHOTS
    sampler.options.simulator.seed_simulator = SIM_SEED
    fidelity = ComputeUncompute(sampler=sampler, pass_manager=pass_manager)
    # enforce_psd=False: keep the sampled kernel entries as measured, exactly as the hardware kernel is
    # (the default would replace the symmetric training matrix by its eigenvalue-clipped projection).
    quantum_kernel = FidelityQuantumKernel(feature_map=feature_map, fidelity=fidelity, enforce_psd=False)

    probe = feature_map.assign_parameters(X_train[0]).copy()
    probe.measure_all()
    try:
        layout = pass_manager.run(probe).layout.final_index_layout(filter_ancillas=True)
        print(f"Physical qubits used by the transpiled circuit (first kernel entry): {layout}")
    except Exception as exc:
        print(f"(could not read transpiled layout: {type(exc).__name__})")

    print(f"Computing noisy kernel matrices ({SHOTS} shots/entry, simulator seed {SIM_SEED}; "
          f"simulated shots, no hardware minutes)...")
    K_train = quantum_kernel.evaluate(x_vec=X_train)
    K_test = quantum_kernel.evaluate(x_vec=X_test, y_vec=X_train)

    clf = SVC(kernel="precomputed").fit(K_train, y_train)
    y_pred = clf.predict(K_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n=== Noisy simulator ({meta['backend']} calibration last updated {meta['calibration_last_update']}) ===")
    print(f"angle scale {ANGLE_SCALE}; Accuracy: {acc:.3f}, F1: {f1:.3f}")
    print(classification_report(y_test, y_pred, target_names=["ALL", "AML"]))

    np.save(f"{DATA_DIR}/K_train_noisy{args.out_suffix}.npy", K_train)
    np.save(f"{DATA_DIR}/K_test_noisy{args.out_suffix}.npy", K_test)

    ideal_tr = f"{DATA_DIR}/K_train_ideal_scale005.npy"
    ideal_te = f"{DATA_DIR}/K_test_ideal_scale005.npy"
    if os.path.exists(ideal_tr):
        Ki = np.load(ideal_tr)
        off = ~np.eye(len(Ki), dtype=bool)
        print(f"Train block off-diagonal vs exact noiseless kernel: mean |diff| = {np.abs(K_train - Ki)[off].mean():.4f}, "
              f"max |diff| = {np.abs(K_train - Ki)[off].max():.4f}")
        if os.path.exists(ideal_te):
            p_ideal = SVC(kernel="precomputed").fit(Ki, y_train).predict(np.load(ideal_te))
            print(f"Exact noiseless test acc/F1 from saved kernels: {accuracy_score(y_test, p_ideal):.3f}/"
                  f"{f1_score(y_test, p_ideal, zero_division=0):.3f}; noisy minus exact: "
                  f"acc {acc - accuracy_score(y_test, p_ideal):+.3f}, F1 {f1 - f1_score(y_test, p_ideal, zero_division=0):+.3f}")
    print("Full three-way kernel comparison: see 10_three_way_comparison.py")


if __name__ == "__main__":
    main()
