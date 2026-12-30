#!/usr/bin/env python3
"""Results of a device whose cards have different power limits, one group per limit.

Usage: python3 power_split.py PREDICTIONS_DIR OUT_DIR [RUNS_DIR]

PLAN-C.md revision 6 reports the A100 at each power limit beside the pooled value.
This was added after the first A100 results were seen. The groups come only from the
power limit NVML gives for each card, so no card is placed by its result. Everything
else is analyze_c.py's own code: this script only chooses which instances it reads.

It writes two tables for every device with more than one power limit:
power_split.csv has the median, min and max over instances of the sustained bandwidths,
the efficiencies, the square-GEMM rates and the knees. power_split_labels.csv has the
share of memory and compute labels that agree. "pooled" rows cover every instance.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_c  # noqa: E402
import grid  # noqa: E402
import launchlib  # noqa: E402
import predict_c  # noqa: E402

FLOOR = 3  # PLAN-C.md: a device needs three instances
POOLED = "pooled"


def groups(instances: list[dict]) -> dict[str, dict[str, list[str]]]:
    """{device: {power limit in W, or "pooled": [instance]}} for devices with more than one limit."""
    limits: dict[str, dict[int, list[str]]] = {}
    for info in instances:
        limit = info["env"].get("power_limit_mw")
        if not limit:
            raise SystemExit(f"{info['instance']} has no power limit on record")
        limits.setdefault(info["device"], {}).setdefault(round(limit / 1000), []).append(info["instance"])
    return {device: {**{str(w): sorted(names) for w, names in sorted(by.items())},
                     POOLED: sorted(n for names in by.values() for n in names)}
            for device, by in limits.items() if len(by) > 1}


def split(plan: dict, registry, observations: list[dict], instances: list[dict]) -> tuple[list[dict], list[dict]]:
    """(values, labels), one row per device, group and quantity."""
    values, labels = [], []
    for device, by in groups(instances).items():
        for group, names in by.items():
            part = analyze_c.Analysis(plan, registry, [o for o in observations if o["instance"] in names],
                                      [i for i in instances if i["instance"] in names])
            head = {"device": device, "power_limit_w": group}
            found: dict[tuple, list[float]] = {}
            for row in part.per_instance():
                found.setdefault((row["variant"], row["quantity"], row["detail"]), []).append(row["value"])
            for (variant, quantity, detail), seen in found.items():
                stats = analyze_c.across(seen)
                values.append({"variant": variant, **head, "quantity": quantity, "detail": detail,
                               "instances": stats["n"], "median": stats["median"], "min": stats["min"],
                               "max": stats["max"], "below_floor": stats["n"] < FLOOR})
            for row in part.label_summary(part.labels(part.knees(), part.held_out())):
                if row["device"] == device:
                    labels.append({**row, **head, "instances": len(names), "below_floor": len(names) < FLOOR})
    return values, labels


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        print(__doc__, file=sys.stderr)
        return 2
    plan = grid.load_plan()
    registry = predict_c.Registry(plan)
    analyze_c.check_registry_predictions(plan, registry, Path(argv[1]))
    observations, instances = analyze_c.load_observations(plan, Path(argv[3]) if len(argv) == 4 else launchlib.RUNS_DIR)
    values, labels = split(plan, registry, observations, instances)
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    analyze_c.write(out / "power_split.csv", values)
    analyze_c.write(out / "power_split_labels.csv", labels)
    for device, by in groups(instances).items():
        print(f"{device}: " + ", ".join(f"{group} {len(names)}" for group, names in by.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
