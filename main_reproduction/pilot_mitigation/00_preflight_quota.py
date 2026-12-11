"""Read-only pre-flight: usage limit and remaining QPU time of every saved account, and recent job activity on each.

Submits nothing and uses no QPU time. Prints only saved-account labels and numbers: no tokens, no instance
identifiers, no job IDs.
"""
import re
from collections import Counter
from datetime import datetime, timedelta, timezone

from qiskit_ibm_runtime import QiskitRuntimeService

NUMERIC_OK = re.compile(r"(?i)(remaining|used|usage|consumed|limit|allocat|quota|seconds|minutes|period|start|end|reset|expire|promo|plan)")

accounts = sorted(QiskitRuntimeService.saved_accounts().keys())      # labels only; the account values are never printed
print("saved accounts:", accounts)
now = datetime.now(timezone.utc)
for name in accounts:
    print(f"\n=== account '{name}' ===")
    try:
        svc = QiskitRuntimeService(name=name)
        u = svc.usage()
        print("usage keys:", sorted(u.keys()) if isinstance(u, dict) else type(u).__name__)
        if isinstance(u, dict):
            for k, v in u.items():
                if NUMERIC_OK.search(k) and not isinstance(v, (dict, list)):
                    print(f"  {k}: {v}")
                elif isinstance(v, dict):
                    print(f"  {k}: " + ", ".join(f"{a}={b}" for a, b in v.items() if NUMERIC_OK.search(a) and not isinstance(b, (dict, list))))
        jobs = svc.jobs(limit=200, created_after=now - timedelta(days=28), descending=True)
        pref = Counter()
        states = Counter()
        newest = None
        for j in jobs:
            tags = j.tags or []
            t = tags[0] if tags else "(untagged)"
            m = re.match(r"^(project\d+(?:-[a-z]+)?|[A-Za-z]+\d*)", t)
            pref[m.group(1) if m else t[:20]] += 1
            states[str(j.status())] += 1
            c = j.creation_date
            newest = c if newest is None or c > newest else newest
        print(f"  jobs created in the last 28 days: {len(jobs)}; by tag prefix: {dict(pref)}; states: {dict(states)}")
        print(f"  most recent job created: {newest:%Y-%m-%d %H:%M} UTC" if newest else "  no jobs in the last 28 days")
    except Exception as exc:
        print(f"  could not query this account: {type(exc).__name__}: {str(exc)[:120]}")
