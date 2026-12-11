"""Readout-correction pilot: live test and real batch on ibm_marrakesh (see PREREGISTRATION.md, sections 3 and 8).

    python 03_run_pilot.py --stage live      # two small jobs (3 pair circuits; one 8,192-shot assignment circuit), evaluates the gate
    python 03_run_pilot.py --stage batch     # the 632-pub job; refuses to run unless the live test recorded PASS
    python 03_run_pilot.py --stage collect --label batch    # re-collect a job already recorded in the mapping (idempotent)

Order of writes: the job ID goes into job_mapping_pilot.json right after the job is created; the raw counts of every pub go
to raw_counts_<label>.json immediately on retrieval, before any analysis. No tokens or instance identifiers are printed.
"""
import argparse
import json
import logging
import os
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np

import pilot_common as pc

logging.disable(logging.WARNING)
warnings.filterwarnings("ignore", category=DeprecationWarning)

ACCOUNT = "personal"
WINDOW = "P"
MAPPING = f"{pc.HERE}/job_mapping_pilot.json"
CALIBRATION = f"{pc.HERE}/calibration_in_effect_pilot.json"
LIVE_RESULT = f"{pc.HERE}/live_test_result.txt"
TAGS = {
    "live_pairs": f"project7-pilotmit-personal-w{WINDOW}-live-3pairs",
    "live_am": f"project7-pilotmit-personal-w{WINDOW}-live-am0-8192sh",
    "batch": f"project7-pilotmit-personal-w{WINDOW}-amABC-pairs0-200",
}
N_PAIRS = 200
RANGES = {"AM1": (0, 16), "A": (16, 216), "B": (216, 416), "C": (416, 616), "AM2": (616, 632)}
PROJECTION_LIMIT_S = 360.0
UNITS_BATCH = (600 * pc.SHOTS_PAIR + 32 * pc.SHOTS_AM) / 1024        # 856


def load_json(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def preflight(svc):
    """Usage-limit and activity check on the account; aborts if jobs from other projects or unfinished jobs are present. Prints counts only."""
    u = svc.usage()
    remaining = u["usage_remaining_seconds"]
    print(f"preflight: account '{ACCOUNT}': {remaining} s remaining of {u.get('usage_limit_seconds')} s in the current period")
    if remaining < 600:
        sys.exit("ABORT: less than 600 s remaining")
    jobs = svc.jobs(limit=100, created_after=datetime.now(timezone.utc) - timedelta(hours=24), descending=True)
    foreign = sum(1 for j in jobs if not any(t.startswith("project7") for t in (j.tags or [])))
    active = [j for j in jobs if not any(s in str(j.status()).upper() for s in ("DONE", "ERROR", "CANCEL"))]
    print(f"preflight: jobs on the account in the last 24 h: {len(jobs)}; not tagged project7: {foreign}; not finished: {len(active)}")
    if foreign or active:
        sys.exit("ABORT: other activity on the account; resolve before submitting")


def make_sampler(backend, tag):
    sampler = pc.Sampler(mode=backend)
    sampler.options.default_shots = pc.SHOTS_PAIR
    sampler.options.environment.job_tags = [tag]
    return sampler


def record(entry):
    m = load_json(MAPPING, {"_note": "Readout-correction pilot job mapping, written automatically.", "backend": pc.BACKEND, "account": ACCOUNT, "jobs": []})
    m["jobs"] = [e for e in m["jobs"] if e["label"] != entry["label"]] + [entry]
    save_json(MAPPING, m)


def entry_of(label):
    for e in load_json(MAPPING, {"jobs": []})["jobs"]:
        if e["label"] == label:
            return e
    return None


def counts_vector(bitarray):
    vec = np.zeros(2 ** pc.N_QUBITS, dtype=int)
    for bits, c in bitarray.get_counts().items():
        vec[int(bits, 2)] += c
    return vec


def submit(svc, backend, pubs, label, ranges, expected):
    """Submit, write the job ID to the mapping at once, verify the tag by re-fetching."""
    tag = TAGS[label]
    job = make_sampler(backend, tag).run(pubs)
    job_id = job.job_id()
    entry = {"label": label, "job_id": job_id, "tag": tag, "n_pubs": len(pubs), "pub_ranges": ranges,
             "submitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": "submitted"}
    record(entry)
    print(f"[{label}] submitted: {len(pubs)} pubs, job ID recorded in {os.path.basename(MAPPING)}")
    fetched = svc.job(job_id)
    entry["tag_verified"] = (list(fetched.tags or []) == [tag])
    print(f"[{label}] tag verified by re-fetch: {entry['tag_verified']} ({fetched.tags})")
    record(entry)
    return job


def confirm_inputs(svc, entry, expected):
    """Re-fetch the job and confirm circuit count, shots per pub, parameter values and arm ranges against the plan."""
    fetched = svc.job(entry["job_id"])
    pubs = fetched.inputs["pubs"]
    ok = len(pubs) == entry["n_pubs"]
    problems = []
    if not ok:
        problems.append(f"pub count {len(pubs)} != {entry['n_pubs']}")
    for k, (exp_vals, exp_shots, exp_x) in enumerate(expected):
        p = pubs[k]
        qc = p[0]
        if exp_vals is not None and not np.allclose(np.asarray(p[1], dtype=float).ravel(), exp_vals):
            problems.append(f"pub {k}: parameter values differ")
        if exp_shots is not None and len(p) > 2 and p[2] != exp_shots:
            problems.append(f"pub {k}: shots {p[2]} != {exp_shots}")
        if exp_x is not None and qc.count_ops().get("x", 0) != exp_x:
            problems.append(f"pub {k}: x count {qc.count_ops().get('x', 0)} != {exp_x}")
        if exp_vals is not None and qc.count_ops().get("cz", 0) != 10:
            problems.append(f"pub {k}: cz count {qc.count_ops().get('cz', 0)} != 10")
        if len(problems) > 5:
            break
    entry["confirmed_inputs"] = {"n_pubs_fetched": len(pubs), "problems": problems}
    print(f"[{entry['label']}] re-fetched inputs: {len(pubs)} pubs, ranges {entry['pub_ranges']}: " + ("CONFIRMED" if not problems else "PROBLEMS " + "; ".join(problems)))
    return not problems


def collect(svc, entry, expected_shots):
    """Retrieve results; raw counts to disk first; then usage, timestamps, calibration in effect."""
    job = svc.job(entry["job_id"])
    result = job.result()
    rows = []
    for k, pub_result in enumerate(result):
        data = pub_result.data
        bits = data[list(data.keys())[0]]
        vec = counts_vector(bits)
        rows.append({"pub": k, "shots": int(vec.sum()), "counts": vec.tolist()})
    raw_path = f"{pc.HERE}/raw_counts_{entry['label']}.json"
    save_json(raw_path, {"job_label": entry["label"], "outcome_index": "integer value of the returned bitstring (qubit 0 = least significant bit)", "pubs": rows})
    print(f"[{entry['label']}] raw counts written: {os.path.basename(raw_path)} ({len(rows)} pubs)")
    ok_counts = len(rows) == entry["n_pubs"] and all(r["shots"] == expected_shots[k] for k, r in enumerate(rows))
    usage = None
    for _ in range(20):
        try:
            usage = job.usage()
            if usage is not None:
                break
        except Exception:
            pass
        time.sleep(3)
    ts = job.metrics().get("timestamps", {})
    start = ts.get("running") or ts.get("created")
    entry.update({"status": str(job.status()), "usage_s": usage, "timestamps": ts, "counts_as_expected": bool(ok_counts)})
    try:
        t = datetime.fromisoformat(start.replace("Z", "+00:00"))
        p = job.backend().properties(datetime=t)
        qubits = {}
        for q in range(pc.N_QUBITS):
            rec = {"t1_us": p.t1(q) * 1e6, "t2_us": p.t2(q) * 1e6, "readout_error": p.readout_error(q)}
            for name in ("prob_meas0_prep1", "prob_meas1_prep0"):
                try:
                    rec[name] = p.qubit_property(q, name)[0]
                except Exception:
                    pass
            qubits[str(q)] = rec
        cal = {"label": entry["label"], "job_id": entry["job_id"], "running_start": start,
               "calibration_last_update": str(p.last_update_date), "qubits": qubits,
               "cz_error": {f"{a}-{b}": p.gate_error("cz", [a, b]) for a, b in [(0, 1), (1, 2), (2, 3)]}}
        allcal = [c for c in load_json(CALIBRATION, []) if c["label"] != entry["label"]] + [cal]
        save_json(CALIBRATION, allcal)
        entry["calibration_last_update"] = cal["calibration_last_update"]
    except Exception as exc:
        entry["calibration_error"] = f"{type(exc).__name__}"
    record(entry)
    print(f"[{entry['label']}] status {entry['status']}; usage {usage} s; counts as expected: {ok_counts}; calibration {entry.get('calibration_last_update', 'NOT RECORDED')}")
    return rows


def live_pairs(pairs):
    order = np.argsort([p[3] for p in pairs])
    return [int(order[0]), int(order[len(order) // 2]), int(order[-1])]


def evaluate_live(pairs):
    pr = load_json(f"{pc.HERE}/raw_counts_live_pairs.json", None)
    ar = load_json(f"{pc.HERE}/raw_counts_live_am.json", None)
    e_pairs, e_am = entry_of("live_pairs"), entry_of("live_am")
    lines, ok = [], True
    idx = live_pairs(pairs)
    for n, k in enumerate(idx):
        raw = pr["pubs"][n]["counts"][0] / pr["pubs"][n]["shots"]
        good = abs(raw - pairs[k][3]) < 0.15 and pr["pubs"][n]["shots"] == pc.SHOTS_PAIR
        ok &= good
        lines.append(f"pair ({pairs[k][0]},{pairs[k][1]}): exact {pairs[k][3]:.4f}, raw {raw:.4f}, shots {pr['pubs'][n]['shots']}: {'ok' if good else 'FAIL'}")
    f0 = ar["pubs"][0]["counts"][0] / ar["pubs"][0]["shots"]
    good = f0 > 0.85 and ar["pubs"][0]["shots"] == pc.SHOTS_AM
    ok &= good
    lines.append(f"assignment circuit state 0000: frequency of 0000 = {f0:.4f}, shots {ar['pubs'][0]['shots']}: {'ok' if good else 'FAIL'}")
    tags_ok = bool(e_pairs.get("tag_verified")) and bool(e_am.get("tag_verified"))
    inputs_ok = not e_pairs["confirmed_inputs"]["problems"] and not e_am["confirmed_inputs"]["problems"]
    ok &= tags_ok and inputs_ok and bool(e_pairs["counts_as_expected"]) and bool(e_am["counts_as_expected"])
    lines.append(f"tags verified: {tags_ok}; inputs confirmed: {inputs_ok}; counts as expected: {e_pairs['counts_as_expected']} / {e_am['counts_as_expected']}")
    u_p, u_a = e_pairs["usage_s"], e_am["usage_s"]
    r = max(0.285, (u_a - u_p) / 5.0)
    proj = 3.0 + UNITS_BATCH * r
    proj_ok = proj <= PROJECTION_LIMIT_S
    ok &= proj_ok
    lines.append(f"usage: 3-pair job {u_p} s, 1 x 8192-shot job {u_a} s; r = max(0.285, ({u_a} - {u_p}) / 5) = {r:.3f} s per 1024 shots; "
                 f"projected batch cost P = 3 + {UNITS_BATCH:.0f} x r = {proj:.0f} s ({proj / 60:.1f} min); limit {PROJECTION_LIMIT_S:.0f} s: {'ok' if proj_ok else 'EXCEEDED'}")
    lines.append("LIVE TEST: " + ("PASS" if ok else "FAIL"))
    open(LIVE_RESULT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["live", "batch", "collect"])
    ap.add_argument("--label")
    args = ap.parse_args()

    svc = pc.get_service(ACCOUNT)
    pairs = pc.load_pairs()
    assert len(pairs) == N_PAIRS
    if args.stage == "collect":
        e = entry_of(args.label)
        shots = {"live_pairs": [pc.SHOTS_PAIR] * 3, "live_am": [pc.SHOTS_AM],
                 "batch": [pc.SHOTS_AM] * 16 + [pc.SHOTS_PAIR] * 600 + [pc.SHOTS_AM] * 16}[args.label]
        collect(svc, e, shots)
        return

    preflight(svc)
    backend = svc.backend(pc.BACKEND)
    isa, _ = pc.fidelity_circuit(backend)
    am = pc.assignment_circuits(backend)
    X = pc.scaled_train()
    vals = pc.pair_values(pairs, X)

    if args.stage == "live":
        idx = live_pairs(pairs)
        pubs1 = [(isa, vals[k]) for k in idx]
        exp1 = [(vals[k], None, None) for k in idx]
        j1 = submit(svc, backend, pubs1, "live_pairs", {"pairs": [list(map(int, pairs[k][:2])) for k in idx]}, exp1)
        j2 = submit(svc, backend, [(am[0], None, pc.SHOTS_AM)], "live_am", {"state": 0}, None)
        e1, e2 = entry_of("live_pairs"), entry_of("live_am")
        confirm_inputs(svc, e1, exp1)
        confirm_inputs(svc, e2, [(None, pc.SHOTS_AM, 0)])
        collect(svc, e1, [pc.SHOTS_PAIR] * 3)
        collect(svc, e2, [pc.SHOTS_AM])
        evaluate_live(pairs)
        return

    # batch
    if not os.path.exists(LIVE_RESULT) or "LIVE TEST: PASS" not in open(LIVE_RESULT).read():
        sys.exit("ABORT: the live test has not recorded PASS")
    if entry_of("batch") is not None:
        sys.exit("ABORT: a batch job is already recorded in the mapping; use --stage collect --label batch")
    pubs, expected = [], []
    for s in range(16):
        pubs.append((am[s], None, pc.SHOTS_AM)); expected.append((None, pc.SHOTS_AM, bin(s).count("1")))
    for rep in range(pc.N_REPLICATES):
        for k in range(N_PAIRS):
            pubs.append((isa, vals[k])); expected.append((vals[k], None, None))
    for s in range(16):
        pubs.append((am[s], None, pc.SHOTS_AM)); expected.append((None, pc.SHOTS_AM, bin(s).count("1")))
    assert len(pubs) == 632 and RANGES["AM2"][1] == 632
    ranges = {k: list(v) for k, v in RANGES.items()}
    ranges["pairs_file"] = "pilot_pairs.csv (each replicate runs the 200 pairs in file order)"
    submit(svc, backend, pubs, "batch", ranges, expected)
    e = entry_of("batch")
    confirm_inputs(svc, e, expected)
    record(e)
    shots = [pc.SHOTS_AM] * 16 + [pc.SHOTS_PAIR] * 600 + [pc.SHOTS_AM] * 16
    collect(svc, e, shots)


if __name__ == "__main__":
    main()
