"""Shared helpers for the DD / gate-twirling pilot (PREREGISTRATION.md). Circuit construction identical to the readout pilot
and to hardware/06_pair_batch_kernel.py (physical qubits 0 to 3 pinned)."""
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
ACCOUNT = "personal"
LAYOUT = [0, 1, 2, 3]
N_QUBITS = 4
SHOTS = 1024
SHOTS_AM = 8192
SHOTS_CONTROL = 4096
ARMS = ("base", "dd", "tw", "ddtw")
CONTROL_QUBIT = 2
CONTROL_DELAYS_US = (20, 50, 100)
N_LIVE_PAIRS = 10
WINDOW = "P2"
TAG_PREFIX = f"project7-pilotddtw-personal-w{WINDOW}"


def arm_flags(arm):
    return arm in ("dd", "ddtw"), arm in ("tw", "ddtw")        # (dd, twirl)


def tag_for(kind, arm=None, rep=None):
    if kind == "batch":
        return f"{TAG_PREFIX}-{arm}-r{rep}-pairs0-200"
    if kind == "live":
        return f"{TAG_PREFIX}-live-{arm}"
    return f"{TAG_PREFIX}-{kind}"                             # am1, am2, pc-ddoff, pc-ddon


def apply_options(sampler, dd, tw, tag):
    """Every option of the arm is set explicitly (baseline: DD and twirling disabled)."""
    o = sampler.options
    o.default_shots = SHOTS
    o.dynamical_decoupling.enable = bool(dd)
    if dd:
        o.dynamical_decoupling.sequence_type = "XpXm"
    o.twirling.enable_gates = bool(tw)
    o.twirling.enable_measure = False
    if tw:
        o.twirling.num_randomizations = 16
        o.twirling.shots_per_randomization = 64
    o.environment.job_tags = [tag]


def expected_options(dd, tw):
    """What job.inputs['options'] must echo (subset comparison)."""
    exp = {"default_shots": SHOTS,
           "dynamical_decoupling": {"enable": bool(dd)},
           "twirling": {"enable_gates": bool(tw), "enable_measure": False}}
    if dd:
        exp["dynamical_decoupling"]["sequence_type"] = "XpXm"
    if tw:
        exp["twirling"].update({"num_randomizations": 16, "shots_per_randomization": 64})
    return exp


def is_subset(exp, got):
    if isinstance(exp, dict):
        return isinstance(got, dict) and all(k in got and is_subset(v, got[k]) for k, v in exp.items())
    return exp == got


def angle_scale():
    return float(open(f"{MAIN}/chosen_angle_scale.txt").read().strip())


def load_pairs():
    with open(f"{HERE}/pilot_pairs.csv", newline="") as f:
        return [(int(r["i"]), int(r["j"]), int(r["bin"]), float(r["k_exact"])) for r in csv.DictReader(f)]


def scaled_train():
    return np.load(f"{MAIN}/X_train.npy") * angle_scale()


def pair_values(pairs, X):
    return [list(X[i]) + list(X[j]) for i, j, *_ in pairs]


def live_pair_indices(pairs):
    order = np.argsort([p[3] for p in pairs])
    return [int(order[k]) for k in np.linspace(0, len(pairs) - 1, N_LIVE_PAIRS).astype(int)]


def get_service():
    return QiskitRuntimeService(name=ACCOUNT)


def pass_manager(backend, layout=LAYOUT):
    return generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=layout)


def feature_map():
    return ZZFeatureMap(feature_dimension=N_QUBITS, reps=1, entanglement="linear")


def fidelity_circuit(backend):
    fm = feature_map()
    fid = ComputeUncompute(sampler=Sampler(mode=backend), pass_manager=pass_manager(backend))
    return fid._construct_circuits([fm], [fm])[0]


def assignment_circuits(backend):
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


def delay_dt(backend, tau_us):
    """tau in dt, rounded to a multiple of the backend's timing constraints (and of 16 dt)."""
    tc = backend.target.timing_constraints()
    step = int(np.lcm.reduce([tc.granularity, tc.pulse_alignment, 16]))
    return int(round(tau_us * 1e-6 / backend.dt / step)) * step


def control_circuits(backend):
    """sx - delay - sx - measure on physical qubit 2 for each delay; returns (ISA circuits, actual delays in microseconds)."""
    pm = pass_manager(backend, layout=[CONTROL_QUBIT])
    out, actual = [], []
    for tau in CONTROL_DELAYS_US:
        d = delay_dt(backend, tau)
        qc = QuantumCircuit(1, 1)
        qc.sx(0)
        qc.delay(d, 0, unit="dt")
        qc.sx(0)
        qc.measure(0, 0)
        out.append(pm.run(qc))
        actual.append(d * backend.dt * 1e6)
    return out, actual
