#!/usr/bin/env python3
"""Test one fixed time per layer against the measured steps (HISTORY.md, change 23).

    python paper/scripts/tp_followup/layer_cost.py [--check]

I added this after reading the results. No verdict uses it. For each vLLM version it takes one number,
the fixed cost a of Llama-3.1-8B at batch 1 on H100-A divided by the model's layers. It adds that
number times the layers to P1, MLSys·im's ServingModel step split ideally over the GPUs, which is what
layer_overhead_ms does. It compares the sum, and P2, with measured steps that did not set the number:

* 0.6.4.post1: the first test's steps in ../gpu-tp-decode/summary.csv, default arm.
* 0.35.0: this test's steps in steps.csv.

It writes layer_cost.csv with one row per step, and prints the median and the largest error of each
group. A group "fit" has the configurations that set the number, so its error is not a test.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

OUTPUT = "layer_cost.csv"
LAYERS = {"llama31_8b": 32, "llama2_13b": 40, "llama31_70b": 80}
CELLS = {"v064": "f1", "v035": "descriptive-v035"}
COLUMNS = ["version", "group", "source", "device", "workload", "tp", "batch", "run", "layer_us", "itl_ms",
           "p1_serving_ms", "p2_composed_ms", "p1_and_layers_ms", "error", "p2_error"]


def read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def layer_ms(root: Path) -> dict[str, float]:
    """{version: fixed cost per layer of Llama-3.1-8B at batch 1 on H100-A, mean over the runs}."""
    rows = [r for r in read(root / "host_share.csv") if r["pod_type"] == "H100-A" and r["workload"] == "llama31_8b"
            and r["batch"] == "1" and r["run"] != "all"]
    return {version: statistics.fmean(float(r["a_ms"]) for r in rows if r["cell"] == cell) / LAYERS["llama31_8b"]
            for version, cell in CELLS.items()}


def group(version: str, device: str, row: dict) -> str:
    """The name of a row's group. The fit used 8B at batch 1 on H100 at TP 2, 4 and 8."""
    degrees = "TP 1" if row["tp"] == "1" else "TP 2 to 8"
    if (device, row["workload"], row["batch"]) == ("H100", "llama31_8b", "1") and row["tp"] != "1":
        return "fit" if version == "v035" else "8B on H100, batch 1, TP 2 to 8"
    models = "8B" if row["workload"] == "llama31_8b" else "13B and 70B" if version == "v064" else "70B"
    return f"{models}, batch {row['batch']}, {degrees}"


def build(root: Path, first: Path) -> list[dict]:
    per_layer = layer_ms(root)
    predictions = {r["id"]: r for r in read(root / "predictions.csv")}
    steps = [("v064", "first test", r["device"], "mean", r, r) for r in read(first / "summary.csv")
             if r["arm"] == "default"]
    steps += [("v035", "follow-up", "H100", r["run"], r, predictions[r["id"]]) for r in read(root / "steps.csv")
              if r["version"] == "v035" and r["knob"] == "none" and r["block"] != "controls"]
    rows = []
    for version, source, device, run, row, predicted in steps:
        itl, p1, p2 = float(row["itl_ms"]), float(predicted["p1_serving_ms"]), float(predicted["p2_composed_ms"])
        total = p1 + per_layer[version] * LAYERS[row["workload"]]
        rows.append({"version": version, "group": group(version, device, row), "source": source, "device": device,
                     "workload": row["workload"], "tp": row["tp"], "batch": row["batch"], "run": run,
                     "layer_us": per_layer[version] * 1e3, "itl_ms": itl, "p1_serving_ms": p1, "p2_composed_ms": p2,
                     "p1_and_layers_ms": total, "error": total / itl - 1, "p2_error": p2 / itl - 1})
    return rows


def report(rows: list[dict]) -> str:
    lines = []
    for version, name in dict.fromkeys((r["version"], r["group"]) for r in rows):
        members = [r for r in rows if (r["version"], r["group"]) == (version, name)]
        errors = [[abs(r[key]) for r in members] for key in ("error", "p2_error")]
        lines.append(f"{version} {name}: {len(members)} steps, " + ", ".join(
            f"{label} {statistics.median(e):.1%} median and {max(e):.1%} at most"
            for label, e in zip(("with the layer time", "P2"), errors))
            + f", mean error {statistics.fmean(r['error'] for r in members):+.1%}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=analyze.DATA)
    parser.add_argument("--first", type=Path, default=analyze.DATA.parent / "gpu-tp-decode")
    parser.add_argument("--check", action="store_true", help=f"fail if the written {OUTPUT} differs")
    args = parser.parse_args(argv)
    rows = build(args.data, args.first)
    text, target = analyze._csv(rows, COLUMNS), args.data / OUTPUT
    if args.check:
        if not target.exists() or target.read_text() != text:
            print(f"stale: {OUTPUT}", file=sys.stderr)
            return 1
        return 0
    target.write_text(text)
    print(report(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
