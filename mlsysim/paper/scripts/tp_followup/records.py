#!/usr/bin/env python3
"""Write pods.csv and gates.csv: every pod the follow-up TP decode test used, and every saved gate result.

They come from the launcher's records (``raw/JOB/pN/pod.json``), the cost ledger and the gate files
that ``l1_gates.py`` saved. Those stay out of the repository, because they have account balances and
the logs of the pods. The tables have no address and no balance. Run it after a job:

    python paper/scripts/tp_followup/records.py

Without the records (a checkout of the repository alone) it writes nothing and exits 1.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import launch  # noqa: E402

POD_COLUMNS = ["job", "pod", "stage", "pod_type", "run", "provider", "place", "cpu_model", "outcome", "created_utc",
               "deleted_utc", "minutes", "cost_usd"]
GATE_COLUMNS = ["job", "gate", "pass"]


def _minutes(record: dict) -> str:
    if not record.get("created_utc") or not record.get("deleted_utc"):
        return ""
    start, end = (datetime.fromisoformat(record[k].replace("Z", "+00:00")) for k in ("created_utc", "deleted_utc"))
    return f"{(end - start).total_seconds() / 60:.0f}"


def pod_rows(data: Path) -> list[dict]:
    """One row per pod, in the order they were created."""
    billed = json.loads((data / launch.BILLED).read_text()) if (data / launch.BILLED).exists() else {}
    rows = []
    for path in data.glob("raw/*/p*/pod.json"):
        record = json.loads(path.read_text())
        side = record.get("pod_side") if isinstance(record.get("pod_side"), dict) else {}
        cost = (billed.get(f"{record.get('provider')}:{record.get('id')}") or {}).get("usd")
        rows.append({**{k: record.get(k) for k in ("stage", "pod_type", "run", "provider", "place", "outcome",
                                                   "created_utc", "deleted_utc")},
                     "job": path.parent.parent.name, "pod": path.parent.name,
                     "cpu_model": (side.get("host_check") or {}).get("cpu_model"), "minutes": _minutes(record),
                     "cost_usd": "" if cost is None else f"{cost:.2f}"})
    return sorted(rows, key=lambda r: (r["created_utc"] or "", r["job"], r["pod"]))


def gate_rows(data: Path, jobs: list[str]) -> list[dict]:
    rows = []
    for job in jobs:
        for path in sorted((data / "raw" / job).glob("*-gates.json")):
            rows += [{"job": job, "gate": g["gate"], "pass": g["pass"]} for g in json.loads(path.read_text())]
    return rows


def _table(rows: list[dict], columns: list[str]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: "" if r.get(k) is None else r[k] for k in columns} for r in rows)
    return out.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=launch.DATA)
    args = parser.parse_args(argv)
    pods = pod_rows(args.data)
    if not pods:
        print(f"no pod records under {args.data / 'raw'}, nothing was written", file=sys.stderr)
        return 1
    finished = list(dict.fromkeys(p["job"] for p in pods if p["outcome"] == "finished"))
    (args.data / "pods.csv").write_text(_table(pods, POD_COLUMNS))
    (args.data / "gates.csv").write_text(_table(gate_rows(args.data, finished), GATE_COLUMNS))
    total = sum(float(p["cost_usd"] or 0) for p in pods)
    print(f"{len(pods)} pods, ${total:.2f} billed, {sum(not p['cost_usd'] for p in pods)} without a bill yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
