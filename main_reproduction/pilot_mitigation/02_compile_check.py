"""Pre-flight acceptance checks 1 and 2 of PREREGISTRATION.md (no job is submitted, no QPU time is used).

1. The compiled pilot circuit matches the main run: 10 CZ, depth 73, gate counts, physical qubits 0 to 3 only.
2. For pairs spanning the exact-kernel bins, the noiseless all-zeros probability of the compiled circuit
   (restricted to its four active qubits) equals the exact kernel value of the main pipeline.
Also compiles the 16 assignment circuits and reports the backend queue state.
Usage: python 02_compile_check.py [saved_account_label]
"""
import logging
import sys
import warnings

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

import pilot_common as pc

logging.disable(logging.WARNING)
warnings.filterwarnings("ignore", category=DeprecationWarning)      # ZZFeatureMap deprecation notice (same class as the main run)
MAIN_SIGNATURE = {"cz": 10, "measure": 4, "rz": 70, "sx": 28}      # hardware/circuit_resources_audit_output.txt
MAIN_DEPTH = 73

account = sys.argv[1] if len(sys.argv) > 1 else "personal"
svc = pc.get_service(account)
backend = svc.backend(pc.BACKEND)
st = backend.status()
print(f"backend {backend.name}: operational={st.operational}, pending jobs={st.pending_jobs}, qubits={backend.num_qubits}")

isa, _ = pc.fidelity_circuit(backend)


def physical_qubits(qc):
    return sorted({qc.find_bit(q).index for inst in qc.data for q in inst.qubits if inst.operation.name != "barrier"})


def gate_counts(qc):
    """Gate counts as in hardware/circuit_resources_audit.py (barriers are not counted)."""
    return {k: v for k, v in dict(qc.count_ops()).items() if k != "barrier"}


ops = gate_counts(isa)
print("pinned layout   :", f"depth={isa.depth()}", f"ops={ops}", f"physical qubits={physical_qubits(isa)}")
ok_sig = ops == MAIN_SIGNATURE and isa.depth() == MAIN_DEPTH and physical_qubits(isa) == [0, 1, 2, 3]
print("check 1 (matches the main run: 10 CZ, depth 73, gate counts, qubits 0-3):", "PASS" if ok_sig else "FAIL")

fm = ZZFeatureMap(feature_dimension=4, reps=1, entanglement="linear")
unpinned = pc.ComputeUncompute(sampler=pc.Sampler(mode=backend),
                               pass_manager=generate_preset_pass_manager(optimization_level=1, backend=backend))._construct_circuits([fm], [fm])[0]
print("unpinned (main-run settings) in this session:", f"depth={unpinned.depth()}", f"ops={gate_counts(unpinned)}",
      f"physical qubits={physical_qubits(unpinned)}")

# check 2: noiseless all-zeros probability of the compiled circuit against the exact kernel
Kex = np.load(f"{pc.MAIN}/K_train_ideal_scale005.npy")
X = pc.scaled_train()
pairs = pc.load_pairs()
chosen = []
for b in range(8):
    chosen.append(next(p for p in pairs if p[2] == b))
chosen += [min(pairs, key=lambda p: p[3]), max(pairs, key=lambda p: p[3])]
phys = physical_qubits(isa)
pmap = {p: k for k, p in enumerate(phys)}
worst = 0.0
for (i, j, b, kex) in chosen:
    vals = pc.pair_values([(i, j)], X)[0]
    bound = isa.assign_parameters(dict(zip(isa.parameters, vals)))
    small = QuantumCircuit(len(phys))
    for inst in bound.data:
        if inst.operation.name in ("measure", "barrier"):
            continue
        small.append(inst.operation, [pmap[bound.find_bit(q).index] for q in inst.qubits])
    p0 = float(abs(Statevector(small).data[0]) ** 2)
    assert abs(kex - Kex[i, j]) < 1e-15
    worst = max(worst, abs(p0 - Kex[i, j]))
    print(f"  pair ({i:2d},{j:2d}) bin {b}: compiled-circuit noiseless P(0000) = {p0:.12f}   main-pipeline exact kernel = {Kex[i, j]:.12f}")
print(f"check 2 (compiled circuit reproduces the exact kernel, {len(chosen)} pairs, worst |difference| = {worst:.2e}):",
      "PASS" if worst < 1e-9 else "FAIL")

am = pc.assignment_circuits(backend)
print("assignment circuits:", len(am), "compiled; physical qubits", sorted({q for c in am for q in physical_qubits(c)}),
      "; ops of s=0:", gate_counts(am[0]), "; ops of s=15:", gate_counts(am[15]))
print("shots per assignment circuit:", pc.SHOTS_AM, "(backend maximum:", getattr(backend, "max_shots", "n/a"), ")")
