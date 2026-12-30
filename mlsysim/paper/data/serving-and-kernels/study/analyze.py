#!/usr/bin/env python3
"""Compare the predictions with the InferenceX measurements, as plan.json declares.

Usage: python3 analyze.py PLAN SNAPSHOT_DIR PREDICTIONS_CSV OUT_DIR

Writes, in OUT_DIR:
  targets.csv      the window's measured medians and spreads per configuration
  calibration.csv  the fitted efficiency of V3 for each device and engine
  results.csv      predicted / measured for every configuration and variant, with its flags
  summary.csv      descriptive summaries over the rows each metric pools
  headline.csv     the declared headline statistics H1, H2 and H3 and their sensitivity checks
"""

import csv
import datetime
import json
import math
import pathlib
import statistics
import sys

import predict

METRICS = {"ttft_ms": ("median_ttft", 1000.0), "tpot_ms": ("median_tpot", 1000.0),
           "tput_per_gpu": ("tput_per_gpu", 1.0)}
FIRST_RUN_DATE, LAST_RUN_DATE = "2025-10-04", "2025-10-09"
ATTEMPT_BEFORE = datetime.datetime(2025, 10, 10, 0, 0, 0, tzinfo=datetime.timezone.utc)


def started(row):
    text = row.get("curve_run_started_at")
    if not text:
        return None
    text = text.replace(" ", "T")
    if text.endswith("+00"):
        text += ":00"
    return datetime.datetime.fromisoformat(text)


def in_window(row):
    """Runs created 2025-10-04 to 2025-10-09 whose attempt started before 2025-10-10."""
    date = row.get("date") or ""
    t = started(row)
    return (FIRST_RUN_DATE <= date <= LAST_RUN_DATE and row.get("curve_date") == date
            and t is not None and t < ATTEMPT_BEFORE)


def config_id(device, engine, tp, isl, osl, conc):
    return f"{device}-{engine}-tp{tp}-{isl}-{osl}-c{conc}"


def load_targets(plan, snapshot):
    """{config_id: {metric: [one value per run in the window]}} from the history files."""
    wanted = {c["config_id"] for c in predict.configs(plan)}
    values = {}
    seen = set()
    for isl, osl in plan["sequences"]:
        rows = json.loads((pathlib.Path(snapshot) / f"history_{isl}_{osl}.json").read_text())
        for r in rows:
            if r.get("model") != "llama70b" or r.get("precision") != "fp8":
                continue
            if r.get("isl") != isl or r.get("osl") != osl:
                continue
            if r.get("spec_method") != "none" or r.get("disagg") or r.get("is_multinode"):
                continue
            if r.get("prefill_tp") != r.get("decode_tp") or not in_window(r):
                continue
            cid = config_id(r["hardware"], r["framework"], r["decode_tp"], isl, osl, r["conc"])
            if cid not in wanted:
                continue
            run = (cid, r.get("run_url"))
            if run in seen:
                raise ValueError(f"two rows for {cid} in run {r.get('run_url')}")
            seen.add(run)
            entry = values.setdefault(cid, {m: [] for m in METRICS})
            for metric, (key, scale) in METRICS.items():
                entry[metric].append(float(r["metrics"][key]) * scale)
    return values


def summarize_target(samples):
    med = statistics.median(samples)
    return med, (max(samples) - min(samples)) / med


def fit_efficiency(predictor, config, layer_ms, bandwidth, target_ttft):
    """Bisection for the efficiency at which predicted TTFT equals the target."""
    def ttft(eta):
        return predictor.predict(config, eta, layer_ms, bandwidth, tput=False)["ttft_ms"]
    lo, hi = 0.01, 1.0
    if target_ttft < ttft(hi):
        return hi, "upper bound"
    if target_ttft > ttft(lo):
        return lo, "lower bound"
    for _ in range(100):
        mid = (lo + hi) / 2
        if ttft(mid) > target_ttft:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-6:
            break
    return (lo + hi) / 2, ""


def calibration_config(block):
    return {"device": block["device"], "engine": block["engine"], "tp": min(block["tp"]),
            "isl": 8192, "osl": 1024, "conc": 4}


def with_interference(pred, config):
    """S1: each of the other conc - 1 prefills during one request replaces one decode step."""
    out = dict(pred)
    conc, n_out = config["conc"], pred["n_out"]
    out["tpot_ms"] = pred["tpot_ms"] + (conc - 1) * (pred["ttft_ms"] - pred["tpot_ms"]) / (n_out - 1)
    out["e2el_s"] = (pred["ttft_ms"] + (n_out - 1) * out["tpot_ms"]) / 1000.0
    out["tput_per_gpu"] = predict.closed_loop_tput(pred["ttft_ms"], out["tpot_ms"], config["isl"], config["osl"],
                                                   conc, config["tp"])
    return out


def trt_batch_wait(config):
    """TensorRT-LLM delays new prefills by up to 20 iterations on 1k/1k below TP 8 (batch_wait settings)."""
    return config["engine"] == "trt" and config["isl"] == config["osl"] == 1024 and config["tp"] < 8


def check_blind_predictions(plan, snapshot, predictions, predictor):
    """Recompute the blind variants and refuse a predictions file that differs."""
    fresh = {(r["config_id"], r["variant"]): r for r in predict.blind_rows(plan, snapshot, predictor)}
    given = {(r["config_id"], r["variant"]): r for r in predictions}
    if set(fresh) != set(given):
        raise ValueError("the predictions file does not list the plan's configurations and variants")
    for key, row in fresh.items():
        for metric in METRICS:
            if not math.isclose(float(given[key][metric]), row[metric], rel_tol=1e-8):
                raise ValueError(f"the predictions file differs from a fresh run at {key} {metric}")
    return fresh


def run(plan, snapshot, predictions, targets, predictor):
    """Return (target rows, calibration rows, result rows)."""
    configs = {c["config_id"]: c for c in predict.configs(plan)}
    missing = sorted(set(configs) - set(targets))
    if missing:
        raise ValueError(f"{len(missing)} configurations have no run in the window, e.g. {missing[:3]}")
    blind = check_blind_predictions(plan, snapshot, predictions, predictor)
    target_rows, medians = [], {}
    for cid in configs:
        row = {"config_id": cid, "runs": len(targets[cid]["ttft_ms"])}
        for metric, samples in targets[cid].items():
            row[metric], row[f"{metric}_spread"] = summarize_target(samples)
        medians[cid] = row
        target_rows.append(row)

    v3_spec = plan["variants"]["V3"]
    calibration_rows, fitted = [], {}
    for block in plan["configurations"]:
        cal = calibration_config(block)
        cal["config_id"] = config_id(cal["device"], cal["engine"], cal["tp"], cal["isl"], cal["osl"], cal["conc"])
        _, _, bandwidth = predict.variant_inputs(plan, snapshot, "V2", cal["device"])
        eta, flag = fit_efficiency(predictor, cal, v3_spec["layer_ms"], bandwidth, medians[cal["config_id"]]["ttft_ms"])
        fitted[(block["device"], block["engine"])] = eta
        calibration_rows.append({"device": block["device"], "engine": block["engine"],
                                 "calibration_config": cal["config_id"], "efficiency": eta, "flag": flag})
    calibration_ids = {r["calibration_config"] for r in calibration_rows}

    result_rows = []
    for cid, config in configs.items():
        _, _, bandwidth = predict.variant_inputs(plan, snapshot, "V2", config["device"])
        v3 = predictor.predict(config, fitted[(config["device"], config["engine"])], v3_spec["layer_ms"], bandwidth)
        variants = {v: blind[(cid, v)] for v in plan["blind_variants"]}
        variants["V3"] = v3
        variants["S1"] = with_interference(v3, config)
        for name, pred in variants.items():
            row = {k: config[k] for k in ("config_id", "device", "engine", "tp", "isl", "osl", "conc")}
            row.update({"variant": name, "set": "primary" if config["tp"] == 1 else "secondary",
                        "calibration": cid in calibration_ids, "memory_limited": pred["memory_limited"],
                        "trt_batch_wait": trt_batch_wait(config)})
            for metric in METRICS:
                ratio = pred[metric] / medians[cid][metric]
                row[f"{metric}_pred"] = pred[metric]
                row[f"{metric}_ratio"] = ratio
                row[f"{metric}_within_spread"] = abs(ratio - 1) <= medians[cid][f"{metric}_spread"]
            result_rows.append(row)
    return target_rows, calibration_rows, result_rows


def pooled(row, metric):
    """Whether a row enters the pooled statistics of a metric (plan.json, pooling)."""
    if row["calibration"] or row["memory_limited"]:
        return False
    return not (metric == "ttft_ms" and row["trt_batch_wait"])


def stats(ratios):
    errors = [abs(x - 1) for x in ratios]
    return {"n": len(ratios), "gmean_ratio": math.exp(statistics.fmean(math.log(x) for x in ratios)),
            "median_abs_error": statistics.median(errors), "max_abs_error": max(errors),
            "share_within_10pct": sum(e <= 0.10 for e in errors) / len(errors),
            "share_within_25pct": sum(e <= 0.25 for e in errors) / len(errors)}


def summarize(result_rows):
    """Descriptive summaries: pooled rows by grouping, and the excluded subgroups on their own."""
    groupings = {"all": lambda r: "all", "device_engine": lambda r: f"{r['device']}-{r['engine']}",
                 "tp": lambda r: str(r["tp"]), "sequence": lambda r: f"{r['isl']}/{r['osl']}",
                 "conc": lambda r: str(r["conc"])}
    groups = {}
    for r in result_rows:
        for metric in METRICS:
            if pooled(r, metric):
                for gname, key in groupings.items():
                    groups.setdefault((r["variant"], r["set"], metric, gname, key(r)), []).append(r)
            elif not r["calibration"]:
                label = "memory_limited" if r["memory_limited"] else "trt_batch_wait"
                groups.setdefault((r["variant"], r["set"], metric, "excluded", label), []).append(r)
    out = []
    for (variant, s, metric, gname, gval), rows in sorted(groups.items()):
        entry = {"variant": variant, "set": s, "metric": metric, "grouping": gname, "group": gval}
        entry.update(stats([r[f"{metric}_ratio"] for r in rows]))
        entry["share_within_spread"] = sum(r[f"{metric}_within_spread"] for r in rows) / len(rows)
        out.append(entry)
    return out


def headline(result_rows):
    """H1, H2 and H3 on the primary set's pooled rows, then the declared sensitivity checks."""
    by = {(r["config_id"], r["variant"]): r for r in result_rows}
    out = []

    def rows_for(variant, metric, s="primary", drop_device=None):
        return [r for r in result_rows if r["variant"] == variant and r["set"] == s and pooled(r, metric)
                and r["device"] != drop_device]

    def level(hid, variant, metric, **kw):
        rows = rows_for(variant, metric, **kw)
        st = stats([r[f"{metric}_ratio"] for r in rows])
        for name in ("gmean_ratio", "median_abs_error"):
            out.append({"id": hid, "variant": variant, "metric": metric, "statistic": name,
                        "value": st[name], "n": st["n"]})

    def change(hid, new, old, metric, s="primary"):
        deltas = [abs(math.log(by[(r["config_id"], new)][f"{metric}_ratio"])) - abs(math.log(r[f"{metric}_ratio"]))
                  for r in rows_for(old, metric, s)]
        out.append({"id": hid, "variant": f"{new} vs {old}", "metric": metric, "statistic": "median_change_abs_log",
                    "value": statistics.median(deltas), "n": len(deltas)})
        out.append({"id": hid, "variant": f"{new} vs {old}", "metric": metric, "statistic": "share_improved",
                    "value": sum(d < 0 for d in deltas) / len(deltas), "n": len(deltas)})

    for metric in METRICS:
        level("H1", "V0", metric)
    for metric in ("tpot_ms", "tput_per_gpu"):
        change("H2", "V1", "V0", metric)
        change("H2", "V2", "V1", metric)
    for metric in METRICS:
        level("H3", "V3", metric)
    for metric in METRICS:
        level("sens-no-mi325x", "V0", metric, drop_device="mi325x")
        level("sens-no-mi325x", "V3", metric, drop_device="mi325x")
        level("sens-secondary", "V0", metric, s="secondary")
        level("sens-secondary", "V3", metric, s="secondary")
    for metric in ("tpot_ms", "tput_per_gpu"):
        change("sens-layer-0.086", "V1h", "V0", metric)
    return out


def write(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in row.items()})


def main(argv):
    if len(argv) != 5:
        sys.exit("usage: analyze.py PLAN SNAPSHOT_DIR PREDICTIONS_CSV OUT_DIR")
    plan = json.loads(pathlib.Path(argv[1]).read_text())
    predictions = list(csv.DictReader(open(argv[3])))
    targets = load_targets(plan, argv[2])
    target_rows, calibration_rows, result_rows = run(plan, argv[2], predictions, targets, predict.Predictor(plan))
    out = pathlib.Path(argv[4])
    out.mkdir(parents=True, exist_ok=True)
    write(out / "targets.csv", target_rows)
    write(out / "calibration.csv", calibration_rows)
    write(out / "results.csv", result_rows)
    write(out / "summary.csv", summarize(result_rows))
    write(out / "headline.csv", headline(result_rows))
    print(f"{len(result_rows)} result rows written to {out}")


if __name__ == "__main__":
    main(sys.argv)
