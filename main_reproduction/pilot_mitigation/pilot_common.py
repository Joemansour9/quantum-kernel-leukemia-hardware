"""Shared helpers for the readout-correction pilot (circuit construction identical to hardware/06_pair_batch_kernel.py,
except that physical qubits 0 to 3 are pinned)."""
import csv
import os

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_machine_learning.state_fidelities import ComputeUncompute

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.dirname(HERE)
BACKEND = "ibm_marrakesh"
LAYOUT = [0, 1, 2, 3]
N_QUBITS = 4
SHOTS_PAIR = 1024
SHOTS_AM = 8192          # per assignment circuit, measured twice (before and after the replicates): 16,384 per state in total
N_AM_SETS = 2
N_REPLICATES = 3
REPLICATES = ("A", "B", "C")


def angle_scale():
    return float(open(f"{MAIN}/chosen_angle_scale.txt").read().strip())


def load_pairs():
    """Rows of pilot_pairs.csv as (i, j, bin, k_exact)."""
    with open(f"{HERE}/pilot_pairs.csv", newline="") as f:
        return [(int(r["i"]), int(r["j"]), int(r["bin"]), float(r["k_exact"])) for r in csv.DictReader(f)]


def scaled_train():
    return np.load(f"{MAIN}/X_train.npy") * angle_scale()


def get_service(name):
    return QiskitRuntimeService(name=name)


def pass_manager(backend):
    return generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=LAYOUT)


def feature_map():
    return ZZFeatureMap(feature_dimension=N_QUBITS, reps=1, entanglement="linear")


def fidelity_circuit(backend):
    """The single compiled (ISA, parametrized) fidelity circuit used for every pair and every replicate."""
    fm = feature_map()
    fid = ComputeUncompute(sampler=Sampler(mode=backend), pass_manager=pass_manager(backend))
    return fid._construct_circuits([fm], [fm])[0], fid


def pair_values(pairs, X):
    """Parameter values per pair, in the order the main run passes them (first state, then second state)."""
    out = []
    for i, j, *_ in pairs:
        out.append(list(X[i]) + list(X[j]))
    return out


def assignment_circuits(backend):
    """16 ISA circuits, one per basis state s (X on qubit k when bit k of s is 1), measured on qubits 0 to 3."""
    pm = pass_manager(backend)
    circs = []
    for s in range(2 ** N_QUBITS):
        qc = QuantumCircuit(N_QUBITS)
        for k in range(N_QUBITS):
            if (s >> k) & 1:
                qc.x(k)
        qc.measure_all()
        circs.append(pm.run(qc))
    return circs
