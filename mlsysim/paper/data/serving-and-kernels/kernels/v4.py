#!/usr/bin/env python3
"""Variant V4 of part A: A's NVIDIA serving rows predicted with part C's measured inputs.

Usage: python3 v4.py V4_INPUTS_JSON OUT_DIR

V4 (PLAN-C.md, declared before C's measurements):
- rows: A's primary pooled rows for H100, H200 and B200, without A's calibration
  configurations. AMD rows are not covered.
- bandwidth: C's sustained bandwidth of each device
- efficiency: C's fp8 efficiency from square GEMMs
- time per layer: 0.052 ms, as in A's V1 to V3
- statistics: A's H1 and H3 statistics (geometric mean of predicted over measured,
  median absolute error) for TTFT, TPOT and throughput, beside A's V2 and V3 on the
  same rows.

A's files are not changed. Before importing A's predict.py and analyze.py this
script checks A's FREEZE.sha256 and the snapshot manifest, so V4 runs on exactly the
code and data A was frozen with, and on A's archived MLSys·im source.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
STUDY = PROJECT / "study"
SNAPSHOT = PROJECT / "snapshots" / "s1-20261219"
MLSYSIM = PROJECT / "src" / "mlsysim"
DEVICES = ("h100", "h200", "b200")
LAYER_MS = 0.052
COMPARE = ("V2", "V3")
METRICS = ("ttft_ms", "tpot_ms", "tput_per_gpu")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_freeze(project: Path = PROJECT) -> None:
    """Every file A froze must still match its hash, and every snapshot file its manifest entry."""
    for line in (project / "study" / "FREEZE.sha256").read_text().splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(maxsplit=1)
        if sha256(project / rel) != expected:
            raise SystemExit(f"A's frozen file {rel} has changed")
    manifest = json.loads((project / "snapshots" / "s1-20261219" / "manifest.json").read_text())
    for entry in manifest["files"]:
        path = project / "snapshots" / "s1-20261219" / (entry["name"] + ".json")
        if sha256(path) != entry["sha256"]:
            raise SystemExit(f"snapshot file {path.name} does not match the manifest")


def import_a():
    for path in (str(MLSYSIM), str(STUDY)):
        if path not in sys.path:
            sys.path.insert(0, path)
    import analyze
    import predict

    return predict, analyze


def v4_rows(plan: dict, inputs: dict, targets: dict, result_rows: list[dict], predictor, predict,
            analyze) -> list[dict]:
    """One V4 row per A configuration on an NVIDIA device, with the same flags as A's rows."""
    medians = {cid: {m: analyze.summarize_target(s)[0] for m, s in t.items()} for cid, t in targets.items()}
    base = {r["config_id"]: r for r in result_rows if r["variant"] == "V2"}
    rows = []
    for config in predict.configs(plan):
        if config["device"] not in DEVICES:
            continue
        spec = inputs[config["device"]]
        pred = predictor.predict(config, spec["efficiency"], LAYER_MS, spec["bandwidth_gbs"])
        ref = base[config["config_id"]]
        row = {k: ref[k] for k in ("config_id", "device", "engine", "tp", "isl", "osl", "conc", "set",
                                   "calibration", "memory_limited", "trt_batch_wait")}
        row["variant"] = "V4"
        for metric in METRICS:
            row[f"{metric}_pred"] = pred[metric]
            row[f"{metric}_ratio"] = pred[metric] / medians[config["config_id"]][metric]
        rows.append(row)
    return rows


def compare(result_rows: list[dict], rows_v4: list[dict], analyze) -> list[dict]:
    """V2, V3 and V4 statistics on the same rows: A's primary pooled NVIDIA rows."""
    out = []
    for metric in METRICS:
        keep = {r["config_id"] for r in rows_v4 if r["set"] == "primary" and analyze.pooled(r, metric)}
        for variant in (*COMPARE, "V4"):
            source = rows_v4 if variant == "V4" else result_rows
            ratios = [r[f"{metric}_ratio"] for r in source if r["variant"] == variant and r["config_id"] in keep]
            st = analyze.stats(ratios)
            out.append({"metric": metric, "variant": variant, "n": st["n"], "gmean_ratio": st["gmean_ratio"],
                        "median_abs_error": st["median_abs_error"]})
    return out


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in row.items()})


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    inputs = json.loads(Path(argv[1]).read_text())
    missing = [d for d in DEVICES if d not in inputs]
    if missing:
        raise SystemExit(f"V4 inputs missing for {missing}")
    check_freeze()
    predict, analyze = import_a()
    plan = json.loads((STUDY / "plan.json").read_text())
    predictions = list(csv.DictReader(open(PROJECT / "out" / "predictions.csv", encoding="utf-8")))
    predictor = predict.Predictor(plan)
    targets = analyze.load_targets(plan, str(SNAPSHOT))
    _, _, result_rows = analyze.run(plan, str(SNAPSHOT), predictions, targets, predictor)
    rows = v4_rows(plan, inputs, targets, result_rows, predictor, predict, analyze)
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    write(out / "v4_results.csv", rows)
    write(out / "v4_headline.csv", compare(result_rows, rows, analyze))
    print(f"{len(rows)} V4 rows written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
