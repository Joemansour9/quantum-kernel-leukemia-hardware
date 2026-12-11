"""
For every hardware job in both job-mapping files, look up (via the service) when it started running and the
backend calibration in effect at that time (IBMBackend.properties(datetime=...)), and record T1/T2/readout error
of physical qubits 0-3 and the CZ error of the couplings (0,1), (1,2), (2,3). Read-only; uses no QPU time.
Output: calibration_regimes_audit_output.txt and calibration/calibration_in_effect_per_job.json.
"""
import json, os
from collections import defaultdict
from qiskit_ibm_runtime import QiskitRuntimeService

D = os.path.dirname(os.path.abspath(__file__))
sets = [("main matrix (ZZ)", json.load(open(f"{D}/job_pair_mapping.json"))["jobs"]),
        ("ablation (Z)", json.load(open(f"{D}/job_mapping_zfeaturemap_ablation.json"))["jobs"])]
svc = {}
rows = []
for label, jobs in sets:
    for jb in jobs:
        acct = "personal" if jb["account"].startswith("personal") else jb["account"]
        svc.setdefault(acct, QiskitRuntimeService(name=acct))
        job = svc[acct].job(jb["job_id"])
        ts = job.metrics()["timestamps"]
        start = ts.get("running") or ts.get("created")
        from datetime import datetime
        t = datetime.fromisoformat(start.replace("Z", "+00:00"))
        be = job.backend()
        p = be.properties(datetime=t)
        rec = {"set": label, "job_id": jb["job_id"], "n_circuits": jb["n_circuits"], "running_start": start,
               "calibration_last_update": str(p.last_update_date),
               "qubits": {str(q): {"t1_us": p.t1(q) * 1e6, "t2_us": p.t2(q) * 1e6, "readout_error": p.readout_error(q)} for q in range(4)},
               "cz_error": {f"{a}-{b}": p.gate_error("cz", [a, b]) for a, b in [(0, 1), (1, 2), (2, 3)]}}
        rows.append(rec)
        print(f"{label:17s} {jb['job_id']} circuits={jb['n_circuits']:4d} running_start={start} calibration_in_effect={rec['calibration_last_update']}")
json.dump(rows, open(f"{D}/calibration/calibration_in_effect_per_job.json", "w"), indent=1)
groups = defaultdict(list)
for r in rows:
    groups[(r["set"], r["calibration_last_update"])].append(r)
print("\n=== Distinct calibration regimes ===")
for (s, cal), rs in groups.items():
    q = rs[0]["qubits"]; cz = rs[0]["cz_error"]
    print(f"{s:17s} calibration {cal}: {len(rs)} jobs, {sum(r['n_circuits'] for r in rs)} circuits")
    print("   T1(us) " + " ".join(f"q{k}={v['t1_us']:.0f}" for k, v in q.items()) + " | T2(us) " + " ".join(f"q{k}={v['t2_us']:.0f}" for k, v in q.items()))
    print("   readout err " + " ".join(f"q{k}={v['readout_error']:.4f}" for k, v in q.items()) + " | CZ err " + " ".join(f"{k}={v:.4f}" for k, v in cz.items()))
print(f"\nTOTAL distinct calibration timestamps: {len({r['calibration_last_update'] for r in rows})}; "
      f"main-matrix regimes: {len({r['calibration_last_update'] for r in rows if r['set'].startswith('main')})}; "
      f"ablation regimes: {len({r['calibration_last_update'] for r in rows if r['set'].startswith('abl')})}")
