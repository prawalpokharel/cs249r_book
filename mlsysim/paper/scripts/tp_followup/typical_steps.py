#!/usr/bin/env python3
"""Look at single steps in place of means: typical host time and the long steps (HISTORY.md, change 23).

    python paper/scripts/tp_followup/typical_steps.py [--check]

I added this after reading the results, to find out why H100-B failed the known-delay check. No
verdict uses it. It needs raw/<run>/p*/traces.tar, which is in the data package and not in this
repository. A run without its archive is left out.

Rows of typical_steps.csv, for Llama-3.1-8B at batch 1 on vLLM 0.6.4.post1:

* One per configuration: the mean and the median step, the typical host time (median step, less the
  median of the fastest rank's forward span, less the GPU time outside it), and the long steps, which
  are more than LONG_MS over the median, as a share of all steps and as their part of the mean.
* For a configuration with a known delay, h_change_ms is the change in typical host time against the
  mean of the two configurations without one. It should be the delay, or 0 for a GPU sleep.
* One per run, "host share", with the share of the fixed cost from typical steps at TP 2, 4 and 8.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import statistics
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

OUTPUT = "typical_steps.csv"
LONG_MS = 0.4
COLUMNS = ["pod_type", "run", "config", "steps", "step_mean_ms", "step_median_ms", "h_typical_ms",
           "long_steps_share", "long_steps_ms", "h_change_ms", "host_share"]


def steps_of(generations: list) -> tuple[list[float], list[float]]:
    """Each decode step's time on rank 0, and the shortest forward span over the ranks in that step."""
    times, forwards = [], []
    for ranks in generations:
        by_rank = {r["rank"]: r["steps"] for r in (ranks["ranks"] if isinstance(ranks, dict) else ranks)}
        count = min(len(steps) for steps in by_rank.values())
        decode = [all(s[i][4] == 1 and s[i][1] is not None and s[i][2] is not None for s in by_rank.values())
                  for i in range(count)]
        for i in range(count - 1):
            if decode[i] and decode[i + 1]:
                times.append(by_rank[0][i + 1][1] - by_rank[0][i][1])
                forwards.append(min(s[i][2] - s[i][1] for s in by_rank.values()))
    return times, forwards


def archived_steps(archive: Path, wanted: set[str]) -> dict:
    """{configuration id: steps_of its span file} for the wanted configurations."""
    out = {}
    with tarfile.open(archive) as tar:
        for member in tar:
            name = Path(member.name)
            if name.parent.name == "spans" and name.name.removesuffix(".json.gz") in wanted:
                out[name.name.removesuffix(".json.gz")] = steps_of(json.loads(gzip.decompress(tar.extractfile(member).read())))
    return out


def run_rows(run: dict, cells: dict, archive: Path, predictions: dict) -> list[dict]:
    """The rows of one run."""
    chosen = {cid: cell for cid, cell in cells.items()
              if cell["config"]["version"] == "v064" and cell["config"]["workload"] == "llama31_8b"
              and cell["config"]["batch"] == 1 and cell["config"]["output_tokens"] == 512
              and cell["config"]["block"] in ("host", "controls")}
    rows, host = {}, {}
    for cid, (times, forwards) in archived_steps(archive, set(chosen)).items():
        middle = statistics.median(times)
        excess = [t - middle for t in times if t - middle > LONG_MS]
        host[cid] = middle - statistics.median(forwards) - chosen[cid]["go"]
        rows[cid] = {"config": cid, "steps": len(times), "step_mean_ms": statistics.fmean(times),
                     "step_median_ms": middle, "h_typical_ms": host[cid],
                     "long_steps_share": len(excess) / len(times), "long_steps_ms": sum(excess) / len(times)}
    for cid, row in rows.items():
        config = chosen[cid]["config"]
        if config["knob"]["kind"] != "none":
            plain = [host[c] for c in rows if chosen[c]["config"]["tp"] == config["tp"]
                     and chosen[c]["config"]["knob"]["kind"] == "none"]
            row["h_change_ms"] = host[cid] - statistics.fmean(plain)
    members = [next(c for c in rows if chosen[c]["config"]["tp"] == tp and chosen[c]["config"]["block"] == "host")
               for tp in analyze.F1_DEGREES]
    step = [rows[c]["step_median_ms"] for c in members]
    h = [host[c] for c in members]
    fit = analyze.decompose([float(predictions[c]["p0_floor_ms"]) for c in members], step, h,
                            [a - b for a, b in zip(step, h)])
    ordered = [rows[cid] for cid in chosen if cid in rows] + [{"config": "host share", "host_share": fit["share"]}]
    return [{"pod_type": run["pod_type"], "run": run["run"], **row} for row in ordered]


def build(root: Path) -> tuple[str, list[str]]:
    """The text of typical_steps.csv, and the names of the runs whose archive is missing."""
    plan_path = root / "plan.json"
    plan, plan_sha = json.loads(plan_path.read_text()), analyze.protocol.sha256_file(plan_path)
    predictions = {r["id"]: r for r in csv.DictReader(io.StringIO((root / "predictions.csv").read_text()))}
    runs, _excluded, _notes = analyze.load_runs(root, plan, plan_sha, predictions)
    cells = analyze.collect(plan, runs)
    rows, missing = [], []
    for run in runs:
        archive = next(iter(sorted((root / "raw" / run["name"]).glob("p*/traces.tar"))), None)
        if archive is None:
            missing.append(run["name"])
        else:
            rows += run_rows(run, cells[(run["pod_type"], run["run"])], archive, predictions)
    return analyze._csv(rows, COLUMNS), missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=analyze.DATA)
    parser.add_argument("--check", action="store_true", help=f"fail if the written {OUTPUT} differs")
    args = parser.parse_args(argv)
    text, missing = build(args.data)
    if missing:
        print(f"no traces.tar for {', '.join(missing)}. {OUTPUT} was not checked or written.", file=sys.stderr)
        return 2
    target = args.data / OUTPUT
    if not args.check:
        target.write_text(text)
    elif not target.exists() or target.read_text() != text:
        print(f"stale: {OUTPUT}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
