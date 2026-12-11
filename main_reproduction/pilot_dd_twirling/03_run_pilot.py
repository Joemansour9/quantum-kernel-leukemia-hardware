"""DD / gate-twirling pilot: live test, positive control and real batch on ibm_marrakesh (see PREREGISTRATION.md).

    python 03_run_pilot.py --stage live                       # 4 arm jobs of 10 pairs + 2 positive-control jobs; evaluates the gate and the cost projection
    python 03_run_pilot.py --stage batch --confirmed [--no-overlay]   # the 8 arm jobs (+ overlay), only after the live test recorded PASS and --confirmed is given
    python 03_run_pilot.py --stage collect --label <label>    # re-collect a job already recorded in the mapping

The job ID goes into job_mapping_ddtw.json right after the job is created; the raw counts of every pub go to raw_counts_<label>.json
immediately on retrieval, before any analysis. Every job is verified (tag, options echo, pub count, shots, circuit, spans) before the next is submitted.
No tokens or instance identifiers are printed.
"""
import argparse
import json
import logging
import os
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timedelta, timezone

import numpy as np

import ddtw_common as dc

logging.disable(logging.WARNING)
warnings.filterwarnings("ignore", category=DeprecationWarning)

MAPPING = f"{dc.HERE}/job_mapping_ddtw.json"
CALIBRATION = f"{dc.HERE}/calibration_in_effect_ddtw.json"
LIVE_RESULT = f"{dc.HERE}/live_test_result.txt"
LIMIT_S = 900.0
CUM_LIMIT_S = 900.0        # stop before submitting any job once the cumulative QPU time of this pilot (live test included) reaches this
OVERHEAD_S = 3.0
RATE_S = 0.285


def load_json(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def record(entry):
    m = load_json(MAPPING, {"_note": "DD / gate-twirling pilot job mapping, written automatically.", "backend": dc.BACKEND, "account": dc.ACCOUNT, "jobs": []})
    m["jobs"] = [e for e in m["jobs"] if e["label"] != entry["label"]] + [entry]
    save_json(MAPPING, m)


def entry_of(label):
    for e in load_json(MAPPING, {"jobs": []})["jobs"]:
        if e["label"] == label:
            return e
    return None


def preflight(svc):
    u = svc.usage()
    rem = u["usage_remaining_seconds"]
    print(f"preflight: account '{dc.ACCOUNT}': {rem} s remaining of {u.get('usage_limit_seconds')} s in the current period")
    if rem < 1200:
        sys.exit("ABORT: less than 1200 s remaining")
    jobs = svc.jobs(limit=100, created_after=datetime.now(timezone.utc) - timedelta(hours=24), descending=True)
    foreign = sum(1 for j in jobs if not any(t.startswith("project7") for t in (j.tags or [])))
    active = [j for j in jobs if not any(s in str(j.status()).upper() for s in ("DONE", "ERROR", "CANCEL"))]
    print(f"preflight: jobs on the account in the last 24 h: {len(jobs)}; not tagged project7: {foreign}; not finished: {len(active)}")
    if foreign or active:
        sys.exit("ABORT: other activity on the account; resolve before submitting")


def counts_vector(bitarray, n_bits):
    vec = np.zeros(2 ** n_bits, dtype=int)
    for bits, c in bitarray.get_counts().items():
        vec[int(bits, 2)] += c
    return vec


def span_types(result):
    try:
        spans = result.metadata["execution"]["execution_spans"]
        seq = getattr(spans, "spans", None)
        seq = list(spans) if seq is None else list(seq)
        return dict(Counter(type(s).__name__ for s in seq))
    except Exception as exc:
        return {"unavailable": type(exc).__name__}


def collect_job(svc, entry):
    """Retrieve results; raw counts to disk first; then usage, timestamps, spans, calibration in effect."""
    job = svc.job(entry["job_id"])
    result = job.result()
    rows = []
    for k, pr in enumerate(result):
        d = pr.data
        bits = d[list(d.keys())[0]]
        n_bits = bits.num_bits
        vec = counts_vector(bits, n_bits)
        rows.append({"pub": k, "shots": int(vec.sum()), "counts": vec.tolist()})
    save_json(f"{dc.HERE}/raw_counts_{entry['label']}.json",
              {"job_label": entry["label"], "outcome_index": "integer value of the returned bitstring (qubit 0 = least significant bit)", "pubs": rows})
    print(f"[{entry['label']}] raw counts written ({len(rows)} pubs)")
    problems = list(entry.get("problems", []))
    if len(rows) != entry["n_pubs"]:
        problems.append(f"result holds {len(rows)} pubs, expected {entry['n_pubs']}")
    bad = [r["pub"] for r in rows if r["shots"] != entry["shots_per_pub"]]
    if bad:
        problems.append(f"{len(bad)} pubs without {entry['shots_per_pub']} shots (first: {bad[:3]})")
    spans = span_types(result)
    twirled = any("Twirled" in n for n in spans)
    if entry["tw"] and not twirled:
        problems.append(f"STOP: twirled arm returned plain spans {spans}")
    if not entry["tw"] and twirled:
        problems.append(f"untwirled arm returned twirled spans {spans}")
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
    entry.update({"status": str(job.status()), "usage_s": usage, "timestamps": ts, "span_types": spans, "problems": problems})
    try:
        t = datetime.fromisoformat(start.replace("Z", "+00:00"))
        p = job.backend().properties(datetime=t)
        qubits = {}
        for q in range(dc.N_QUBITS):
            rec = {"t1_us": p.t1(q) * 1e6, "t2_us": p.t2(q) * 1e6, "readout_error": p.readout_error(q)}
            qubits[str(q)] = rec
        cal = {"label": entry["label"], "job_id": entry["job_id"], "running_start": start, "calibration_last_update": str(p.last_update_date), "qubits": qubits,
               "cz_error": {f"{a}-{b}": p.gate_error("cz", [a, b]) for a, b in [(0, 1), (1, 2), (2, 3)]}}
        save_json(CALIBRATION, [c for c in load_json(CALIBRATION, []) if c["label"] != entry["label"]] + [cal])
        entry["calibration_last_update"] = cal["calibration_last_update"]
    except Exception as exc:
        entry["calibration_error"] = type(exc).__name__
    record(entry)
    print(f"[{entry['label']}] status {entry['status']}; usage {usage} s; spans {spans}; calibration {entry.get('calibration_last_update', 'NOT RECORDED')}; "
          + ("problems: " + "; ".join(problems) if problems else "all checks ok"))
    return entry


def run_job(svc, backend, label, tag, dd, tw, pubs, shots_per_pub, expect_values=None, kind="pairs"):
    """Submit, record the job ID at once, verify tag and inputs by re-fetching, then collect and verify the results."""
    cum = sum((e.get("usage_s") or 0) for e in load_json(MAPPING, {"jobs": []})["jobs"])
    print(f"cumulative QPU time of this pilot so far: {cum} s (stop at {CUM_LIMIT_S:.0f} s)")
    if cum >= CUM_LIMIT_S:
        sys.exit(f"STOP: cumulative QPU time {cum} s has reached {CUM_LIMIT_S:.0f} s")
    sampler = dc.Sampler(mode=backend)
    dc.apply_options(sampler, dd, tw, tag)
    job = sampler.run(pubs)
    entry = {"label": label, "job_id": job.job_id(), "tag": tag, "kind": kind, "dd": bool(dd), "tw": bool(tw), "n_pubs": len(pubs), "shots_per_pub": shots_per_pub,
             "submitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": "submitted", "problems": []}
    record(entry)
    print(f"[{label}] submitted ({len(pubs)} pubs; dd={bool(dd)}, twirl={bool(tw)}); job ID recorded in {os.path.basename(MAPPING)}")
    fetched = svc.job(entry["job_id"])
    problems = entry["problems"]
    entry["tag_verified"] = list(fetched.tags or []) == [tag]
    if not entry["tag_verified"]:
        problems.append(f"tag mismatch {fetched.tags}")
    echoed = fetched.inputs.get("options", {})
    entry["options_echo"] = {k: v for k, v in echoed.items() if k != "environment"}
    if not dc.is_subset(dc.expected_options(dd, tw), echoed):
        problems.append(f"options echo differs from the intended options: {entry['options_echo']}")
    inp = fetched.inputs["pubs"]
    if len(inp) != len(pubs):
        problems.append(f"job inputs hold {len(inp)} pubs, expected {len(pubs)}")
    for k, p in enumerate(inp):
        if len(p) > 2 and p[2] != shots_per_pub:
            problems.append(f"pub {k}: shots {p[2]} != {shots_per_pub}")
            break
        if kind == "pairs":
            qc = p[0]
            ops = qc.count_ops()
            q = sorted({qc.find_bit(x).index for inst in qc.data for x in inst.qubits if inst.operation.name != "barrier"})
            if ops.get("cz", 0) != 10 or qc.depth() != 73 or q != [0, 1, 2, 3]:
                problems.append(f"pub {k}: circuit differs from the main run (cz {ops.get('cz', 0)}, depth {qc.depth()}, qubits {q})")
                break
            if expect_values is not None and not np.allclose(np.asarray(p[1], dtype=float).ravel(), expect_values[k]):
                problems.append(f"pub {k}: parameter values differ")
                break
    print(f"[{label}] tag verified: {entry['tag_verified']}; options echoed: {entry['options_echo']}; inputs: {len(inp)} pubs"
          + ("; PROBLEMS " + "; ".join(problems) if problems else "; inputs CONFIRMED"))
    record(entry)
    return collect_job(svc, entry)


def stop_if_problem(e):
    if e["problems"]:
        sys.exit(f"STOP: job {e['label']}: " + "; ".join(e["problems"]))


def evaluate_live(pairs, overlay=True):
    idx = dc.live_pair_indices(pairs)
    lines, ok = [], True
    c_arm = {}
    for arm in dc.ARMS:
        e = entry_of(f"live_{arm}")
        raw = load_json(f"{dc.HERE}/raw_counts_live_{arm}.json", None)
        dev = [abs(raw["pubs"][n]["counts"][0] / raw["pubs"][n]["shots"] - pairs[k][3]) for n, k in enumerate(idx)]
        good = max(dev) < 0.15 and not e["problems"]
        ok &= good
        u = e["usage_s"]
        c_arm[arm] = max(RATE_S, (u - OVERHEAD_S) / dc.N_LIVE_PAIRS)
        lines.append(f"live {arm:5s}: tag verified {e['tag_verified']}; options echoed {e['options_echo']}; spans {e['span_types']}; max |raw - exact| {max(dev):.3f}; "
                     f"usage {u} s for {dc.N_LIVE_PAIRS} pubs -> c = max({RATE_S}, ({u} - {OVERHEAD_S:.0f}) / {dc.N_LIVE_PAIRS}) = {c_arm[arm]:.3f} s per pub; problems: {e['problems'] or 'none'}; {'ok' if good else 'FAIL'}")
    jobs_cost = {a: OVERHEAD_S + 200 * c_arm[a] for a in dc.ARMS}
    proj = 2 * sum(jobs_cost.values())
    am = 2 * (OVERHEAD_S + 16 * dc.SHOTS_AM / 1024 * RATE_S)
    lines.append("per-job cost (s): " + ", ".join(f"{a} {jobs_cost[a]:.0f}" for a in dc.ARMS))
    lines.append(f"projected batch (8 arm jobs): P = {proj:.0f} s ({proj / 60:.1f} min); overlay jobs add {am:.0f} s; with overlay {proj + am:.0f} s ({(proj + am) / 60:.1f} min); limit {LIMIT_S:.0f} s")
    proj_ok = (proj + am) <= LIMIT_S
    ok &= proj_ok
    # positive control
    eo, en = entry_of("pc_ddoff"), entry_of("pc_ddon")
    ro, rn = load_json(f"{dc.HERE}/raw_counts_pc_ddoff.json", None), load_json(f"{dc.HERE}/raw_counts_pc_ddon.json", None)
    ok &= not (eo["problems"] or en["problems"])
    p1 = lambda r, k: r["pubs"][k]["counts"][1] / r["pubs"][k]["shots"]
    delays = en.get("control_delays_us", list(dc.CONTROL_DELAYS_US))
    lines.append("positive control (qubit 2, sx - delay - sx; no decoherence would give P(1) = 1):")
    any_pass, any_opp = False, False
    for k, tau in enumerate(delays):
        po, pn = p1(ro, k), p1(rn, k)
        se = np.sqrt(pn * (1 - pn) / dc.SHOTS_CONTROL + po * (1 - po) / dc.SHOTS_CONTROL)
        diff = pn - po
        passes = diff > max(0.05, 3 * se)
        opp = pn < po - 3 * se
        any_pass |= passes
        any_opp |= opp
        lines.append(f"   delay {tau:6.1f} us: P(1) DD off {po:.4f}, DD on {pn:.4f}, difference {diff:+.4f} (SE {se:.4f}) -> {'DD helps' if passes else ('DD worse' if opp else 'no difference')}")
    control = "OPPOSITE" if any_opp else ("PASS" if any_pass else "UNINFORMATIVE")
    lines.append(f"POSITIVE CONTROL: {control}")
    lines.append("LIVE TEST: " + ("PASS" if ok else "FAIL"))
    open(LIVE_RESULT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["live", "batch", "collect"])
    ap.add_argument("--label")
    ap.add_argument("--confirmed", action="store_true")
    ap.add_argument("--no-overlay", action="store_true")
    args = ap.parse_args()
    svc = dc.get_service()
    pairs = dc.load_pairs()
    if args.stage == "collect":
        collect_job(svc, entry_of(args.label))
        return
    preflight(svc)
    backend = svc.backend(dc.BACKEND)
    isa = dc.fidelity_circuit(backend)
    X = dc.scaled_train()
    vals = dc.pair_values(pairs, X)

    if args.stage == "live":
        idx = dc.live_pair_indices(pairs)
        for arm in dc.ARMS:
            dd, tw = dc.arm_flags(arm)
            pubs = [(isa, vals[k], dc.SHOTS) for k in idx]
            stop_if_problem(run_job(svc, backend, f"live_{arm}", dc.tag_for("live", arm), dd, tw, pubs, dc.SHOTS, [vals[k] for k in idx]))
        ctrl, actual = dc.control_circuits(backend)
        for label, dd in (("pc_ddoff", False), ("pc_ddon", True)):
            pubs = [(c, None, dc.SHOTS_CONTROL) for c in ctrl]
            e = run_job(svc, backend, label, dc.tag_for("pc-ddon" if dd else "pc-ddoff"), dd, False, pubs, dc.SHOTS_CONTROL, None, kind="control")
            e["control_delays_us"] = actual
            record(e)
            stop_if_problem(e)
        evaluate_live(pairs)
        return

    # batch
    if not args.confirmed:
        sys.exit("ABORT: --confirmed is required to submit the batch")
    if not os.path.exists(LIVE_RESULT) or "LIVE TEST: PASS" not in open(LIVE_RESULT).read():
        sys.exit("ABORT: the live test has not recorded PASS")
    if any(entry_of(f"{a}_r{r}") for a in dc.ARMS for r in (1, 2)):
        sys.exit("ABORT: batch jobs already recorded in the mapping")
    am = dc.assignment_circuits(backend)
    overlay = not args.no_overlay
    if overlay:
        stop_if_problem(run_job(svc, backend, "am1", dc.tag_for("am1"), False, False, [(c, None, dc.SHOTS_AM) for c in am], dc.SHOTS_AM, None, kind="assignment"))
    for rep in (1, 2):
        for arm in dc.ARMS:
            dd, tw = dc.arm_flags(arm)
            pubs = [(isa, vals[k], dc.SHOTS) for k in range(len(pairs))]
            stop_if_problem(run_job(svc, backend, f"{arm}_r{rep}", dc.tag_for("batch", arm, rep), dd, tw, pubs, dc.SHOTS, vals))
    if overlay:
        stop_if_problem(run_job(svc, backend, "am2", dc.tag_for("am2"), False, False, [(c, None, dc.SHOTS_AM) for c in am], dc.SHOTS_AM, None, kind="assignment"))
    cals = sorted({e["calibration_last_update"] for e in load_json(MAPPING, {"jobs": []})["jobs"] if e["label"].rsplit("_", 1)[-1] in ("r1", "r2") or e["label"] in ("am1", "am2")})
    print("batch complete; calibration timestamps over the batch jobs:", cals)


if __name__ == "__main__":
    main()
