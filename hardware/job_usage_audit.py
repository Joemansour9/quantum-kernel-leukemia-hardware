"""
Re-fetch every hardware job recorded in job_pair_mapping.json (main matrix) and
job_mapping_zfeaturemap_ablation.json (ablation) from the IBM service and
print the service's own record: status, backend, tags, creation date, circuit
count (PUBs), shots, and per-job usage seconds. Uses no QPU time; read-only.
"""
import json, os
from qiskit_ibm_runtime import QiskitRuntimeService

D = os.path.dirname(os.path.abspath(__file__))
sets = [("main matrix", json.load(open(f"{D}/job_pair_mapping.json"))["jobs"]),
        ("ZFeatureMap ablation", json.load(open(f"{D}/job_mapping_zfeaturemap_ablation.json"))["jobs"])]
svc = {}
grand = {}
for label, jobs in sets:
    tot_s = tot_c = 0
    print(f"=== {label} ===")
    for jb in jobs:
        acct = "personal" if jb["account"].startswith("personal") else jb["account"]
        svc.setdefault(acct, QiskitRuntimeService(name=acct))
        live = svc[acct].job(jb["job_id"])
        pubs = live.inputs["pubs"]
        n_pub = len(pubs)
        shots = live.inputs["options"].get("default_shots")
        first = live.result()[0].data
        shots_stored = sum(first[list(first.keys())[0]].get_counts().values())
        u = live.usage()
        tot_s += u
        tot_c += n_pub
        print(f"{jb['job_id']} {acct:18s} {str(live.status()):16s} backend={live.backend().name} "
              f"created={live.creation_date:%Y-%m-%d %H:%M} pubs={n_pub:4d} (mapping {jb['n_circuits']:4d}) "
              f"default_shots={shots} stored_counts={shots_stored} usage_s={u} tags={live.tags}")
    print(f"TOTAL {label}: jobs={len(jobs)} pubs={tot_c} usage_s={tot_s}\n")
