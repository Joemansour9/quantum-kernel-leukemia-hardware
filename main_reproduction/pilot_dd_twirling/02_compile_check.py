"""Pre-flight acceptance check 1 of PREREGISTRATION.md (no job is submitted, no QPU time is used), plus client-side validation of the four arms' options.

1. Compiled pilot circuit: 10 CZ, depth 73, gate counts, physical qubits 0 to 3; noiseless all-zeros probability equals the exact kernel value for pairs spanning the bins.
2. The positive-control circuits compile to one delay on physical qubit 2 and two sx.
3. The option sets of the four arms pass the client-side validation and show what would be sent.
"""
import logging
import warnings
from dataclasses import asdict

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

import ddtw_common as dc

logging.disable(logging.WARNING)
warnings.filterwarnings("ignore", category=DeprecationWarning)
MAIN_SIGNATURE = {"cz": 10, "measure": 4, "rz": 70, "sx": 28}
svc = dc.get_service()
backend = svc.backend(dc.BACKEND)
st = backend.status()
print(f"backend {backend.name}: operational={st.operational}, pending jobs={st.pending_jobs}")


def counts(qc):
    return {k: v for k, v in dict(qc.count_ops()).items() if k != "barrier"}


def physical(qc):
    return sorted({qc.find_bit(q).index for inst in qc.data for q in inst.qubits if inst.operation.name != "barrier"})


isa = dc.fidelity_circuit(backend)
ok1 = counts(isa) == MAIN_SIGNATURE and isa.depth() == 73 and physical(isa) == [0, 1, 2, 3]
print(f"pair circuit: depth={isa.depth()} ops={counts(isa)} qubits={physical(isa)}  -> check 1a (as the main run): {'PASS' if ok1 else 'FAIL'}")

Kex = np.load(f"{dc.MAIN}/K_train_ideal_scale005.npy")
X = dc.scaled_train()
pairs = dc.load_pairs()
chosen = [next(p for p in pairs if p[2] == b) for b in range(8)] + [min(pairs, key=lambda p: p[3]), max(pairs, key=lambda p: p[3])]
phys = physical(isa)
pmap = {p: k for k, p in enumerate(phys)}
worst = 0.0
for i, j, b, kex in chosen:
    vals = dc.pair_values([(i, j)], X)[0]
    bound = isa.assign_parameters(dict(zip(isa.parameters, vals)))
    small = QuantumCircuit(len(phys))
    for inst in bound.data:
        if inst.operation.name in ("measure", "barrier"):
            continue
        small.append(inst.operation, [pmap[bound.find_bit(q).index] for q in inst.qubits])
    worst = max(worst, abs(float(abs(Statevector(small).data[0]) ** 2) - Kex[i, j]))
print(f"noiseless all-zeros probability of the compiled circuit against the exact kernel, {len(chosen)} pairs: worst |difference| = {worst:.2e}  -> check 1b: {'PASS' if worst < 1e-9 else 'FAIL'}")

ctrl, actual = dc.control_circuits(backend)
ok2 = True
for c, a, tau in zip(ctrl, actual, dc.CONTROL_DELAYS_US):
    ops = counts(c)
    good = ops.get("delay") == 1 and ops.get("sx") == 2 and physical(c) == [dc.CONTROL_QUBIT]
    ok2 &= good
    print(f"control circuit tau={tau} us (delay used {a:.2f} us): ops={ops} qubits={physical(c)} -> {'ok' if good else 'FAIL'}")
print(f"check 2 (control circuits): {'PASS' if ok2 else 'FAIL'}")

ok3 = True
for arm in dc.ARMS:
    dd, tw = dc.arm_flags(arm)
    s = dc.Sampler(mode=backend)
    dc.apply_options(s, dd, tw, dc.tag_for("live", arm))
    d = asdict(s.options)
    try:
        s._validate_options(d)
        valid = "validates"
    except Exception as e:
        valid, ok3 = f"REJECTED {type(e).__name__}", False
    prog = s._options_class._get_program_inputs(d)["options"]
    prog_show = {k: v for k, v in prog.items() if k != "environment"}
    match = dc.is_subset(dc.expected_options(dd, tw), prog)
    ok3 &= match
    print(f"arm {arm:5s}: {valid}; intended options present in what is sent: {match}; {prog_show}")
print(f"check 3 (option sets): {'PASS' if ok3 else 'FAIL'}")
print("ALL PASS" if (ok1 and worst < 1e-9 and ok2 and ok3) else "SOME CHECK FAILED")
