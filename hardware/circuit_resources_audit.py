"""
Read-only: report gate counts and depth of the circuits ACTUALLY submitted (ISA circuits stored in the
job inputs) for one ZZFeatureMap-kernel job and one ZFeatureMap-kernel job, across every PUB in the job,
plus the pre-transpilation resources of the logical kernel circuit U^dagger(x') U(x).
"""
import numpy as np
from collections import Counter
from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
from qiskit_ibm_runtime import QiskitRuntimeService

def logical(fm):
    qc = fm.assign_parameters(np.full(4, 0.1)).decompose()
    full = qc.compose(qc.inverse())
    ops = dict(full.count_ops())
    return ops, full.depth()

for name, fm in [("ZZFeatureMap(reps=1, linear)", ZZFeatureMap(4, reps=1, entanglement="linear")), ("ZFeatureMap(reps=1)", ZFeatureMap(4, reps=1))]:
    ops, d = logical(fm)
    print(f"LOGICAL kernel circuit {name}: ops={ops} depth={d}")
print()
for label, acct, jid in [("ZZ main-matrix job (155 circuits)", "default-ibm-cloud", "dav7lf492g1c7398flf0"),
                         ("ZZ main-matrix job (748 circuits)", "personal", "dai8l8r9k43c73afmvrg"),
                         ("Z ablation job (650 circuits)", "default-ibm-cloud", "davt5mlj371s73dng9hg")]:
    j = QiskitRuntimeService(name=acct).job(jid)
    pubs = j.inputs["pubs"]
    depth, twoq, tot, layouts, ops_sig = [], [], [], Counter(), Counter()
    for p in pubs:
        qc = p[0]
        ops = qc.count_ops()
        depth.append(qc.depth())
        twoq.append(sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr", "rzz")))
        tot.append(sum(v for k, v in ops.items() if k not in ("barrier", "measure")))
        used = sorted({qc.find_bit(q).index for inst in qc.data for q in inst.qubits if inst.operation.name not in ("barrier",)})
        layouts[tuple(used)] += 1
        ops_sig[tuple(sorted((k, v) for k, v in ops.items() if k not in ("barrier",)))] += 1
    print(f"{label} [{jid}]: pubs={len(pubs)} physical qubits touched={dict(layouts)}")
    print(f"   depth min/mean/max = {min(depth)}/{np.mean(depth):.1f}/{max(depth)}; two-qubit gates min/mean/max = {min(twoq)}/{np.mean(twoq):.1f}/{max(twoq)}; "
          f"non-measure ops min/mean/max = {min(tot)}/{np.mean(tot):.1f}/{max(tot)}")
    print(f"   distinct gate-count signatures: {len(ops_sig)}; most common: {dict(ops_sig.most_common(1)[0][0])}")


# ---------------------------------------------------------------------------------------------------------------
# ALL-JOBS CHECK: every one of the 15 jobs in both mapping files.
import json, os
D = os.path.dirname(os.path.abspath(__file__))
sets = [("ZZ", json.load(open(f"{D}/job_pair_mapping.json"))["jobs"]), ("Z", json.load(open(f"{D}/job_mapping_zfeaturemap_ablation.json"))["jobs"])]
svc = {}
sigs = {"ZZ": set(), "Z": set()}
qubit_sets, opts, n_jobs = set(), set(), 0
for kind, jobs in sets:
    for jb in jobs:
        acct = "personal" if jb["account"].startswith("personal") else jb["account"]
        svc.setdefault(acct, QiskitRuntimeService(name=acct))
        j = svc[acct].job(jb["job_id"])
        n_jobs += 1
        opts.add(json.dumps(j.inputs["options"], sort_keys=True))
        for p in j.inputs["pubs"]:
            qc = p[0]
            ops = qc.count_ops()
            used = tuple(sorted({qc.find_bit(q).index for inst in qc.data for q in inst.qubits if inst.operation.name != "barrier"}))
            qubit_sets.add(used)
            sigs[kind].add((qc.depth(), tuple(sorted((k, v) for k, v in ops.items() if k != "barrier"))))
print()
print(f"ALLJOBS: jobs checked = {n_jobs}")
print(f"ALLJOBS: distinct physical-qubit sets over all PUBs of all jobs = {sorted(qubit_sets)}")
print(f"ALLJOBS: distinct job option dictionaries = {sorted(opts)}")
for kind in ("ZZ", "Z"):
    s = sigs[kind]
    print(f"ALLJOBS: kernel {kind}: distinct (depth, gate-count) signatures over all PUBs = {len(s)}; "
          f"depths = {sorted({d for d, _ in s})}; two-qubit gate counts = {sorted({sum(v for k, v in o if k in ('cz', 'cx', 'ecr')) for _, o in s})}")
