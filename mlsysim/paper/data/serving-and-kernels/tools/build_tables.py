"""Builds the PR's tables from the frozen outputs of parts A and C. Usage: python3 build_tables.py PROJECT_DIR"""
import csv, glob, json, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path

root, here = Path(sys.argv[1]), Path(__file__).resolve().parents[1]
C, A, V4 = root / "kernels/out/analysis", root / "out/s1-frozen", root / "kernels/out/v4"
K, S = here / "mlsysim/paper/data/gpu-kernels", here / "mlsysim/paper/data/public-serving"
NAMES = {"h100": "H100", "h200": "H200", "b200": "B200", "b300": "B300", "a100": "A100", "l4": "L4"}
read = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
num = lambda x, n=4: "" if x in ("", None) or not math.isfinite(float(x)) else f"{float(x):.{n}g}"

def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)

# profiler time of the 16 GiB copy, only where the profiler saw the kernel in every call
copy, seconds = defaultdict(list), defaultdict(list)
for launch in glob.glob(str(root / "kernels/runs/*/launch.json")):
    rec = json.load(open(launch))
    if rec.get("status") != "counted": continue
    for f in Path(launch).parent.rglob("*.json"):
        j = json.load(open(f))
        for p in (j.get("points", []) if isinstance(j, dict) else []):
            if p.get("id") == "bw/copy/2^34" and "median_s" in p:
                seconds[rec["device"]].append(p["median_s"])
                k = p.get("kernel_s")
                if k is not None and math.isfinite(float(k)) and (p.get("kernel_launches_per_call") or 0) >= 1: copy[rec["device"]].append(float(k))
sus = [r for r in read(C / "sustained.csv") if r["variant"] == "all"]
babel = {(r["device"], r["point_id"]): r["rate_gbs_median"] for r in read(C / "bandwidth.csv") if r["variant"] == "all" and r["point_id"].startswith("bs/")}
rows = []
for r in sus:
    d = r["device"]; total = float(r["copy_gbs_median"]) * st.median(seconds[d])
    rows.append({"device": NAMES[d], "cards": r["read_instances"], "registry_gbs": num(r["registry_gbs"]), "read_gbs": num(r["read_gbs_median"]),
        "read_gbs_min": num(r["read_gbs_min"]), "read_gbs_max": num(r["read_gbs_max"]), "read_over_registry": num(r["read_over_registry"], 4),
        "triad_gbs": num(r["triad_gbs_median"]), "copy_gbs": num(total / st.median(copy[d]) if copy[d] else r["copy_gbs_median"]),
        "babelstream_dot_gbs": num(babel[(d, "bs/Dot/2^29")]), "babelstream_triad_gbs": num(babel[(d, "bs/Triad/2^29")]), "ubenchx_gbs": num(r["ubenchx_gbs"])})
write(K / "bandwidth.csv", rows)
write(K / "compute_rates.csv", [{"device": NAMES[r["device"]], "precision": r["precision"], "cards": r["instances"], "measured_tflops": num(r["measured_tflops_median"]),
    "measured_tflops_min": num(r["measured_tflops_min"]), "measured_tflops_max": num(r["measured_tflops_max"]), "registry_tflops": num(r["registry_tflops"]),
    "registry_entry": "peak_flops (no entry)" if r["fallback"] == "True" else r["rate_key"], "datasheet_tflops": num(r["datasheet_tflops"]),
    "efficiency": num(r["eta_median"], 4), "efficiency_min": num(r["eta_min"], 4), "efficiency_max": num(r["eta_max"], 4)} for r in read(C / "eta.csv") if r["variant"] == "all"])
kn = [r for r in read(C / "knees.csv") if r["variant"] == "all"]
write(K / "knees.csv", [{"device": NAMES[r["device"]], "model": r["model"], "matrix": r["matrix"], "precision": r["precision"], "cards": r["instances"],
    "measured_m": num(r["knee_m_median"]), "measured_m_min": num(r["knee_m_min"]), "measured_m_max": num(r["knee_m_max"]), "registry_m": num(r["registry_knee_m"]), "measured_inputs_m": num(r["c1_knee_m"])} for r in kn])
G = {"gemm_m_le_16": "matrix multiply, M up to 16", "gemm_m_32_768": "matrix multiply, M 32 to 768", "gemm_m_ge_1024": "matrix multiply, M from 1,024", "attention_prefill": "prefill attention", "attention_decode": "decode attention"}
W = {"registry": "registry", "c1": "measured inputs"}
q = [r for r in read(C / "q4.csv") if r["variant"] == "all"]
write(K / "prediction_errors.csv", [{"device": NAMES.get(r["device"], "all"), "group": G[r["group"]], "prediction": W[r["prediction"]], "points": r["n"], "predicted_over_measured": num(r["gmean_ratio"], 4),
    "median_abs_error": num(r["median_abs_error"], 4), "share_within_10pct": num(r["share_within_10pct"], 4), "share_within_25pct": num(r["share_within_25pct"], 4)} for r in q])
# the label test beside and near the knee: the plan declares only the points more than one octave away
knee = {(r["device"], r["model"], r["matrix"], r["precision"]): float(r["knee_m_median"]) for r in kn}
tally = defaultdict(lambda: [0] * 6)
for r in read(C / "held_out.csv"):
    if r["variant"] != "all" or r["kind"] != "gemm" or r["warm"] == "True": continue
    _, model, matrix, precision, _, _ = r["point_id"].split("/")
    far = math.log2(int(r["m"]) / knee[(r["device"], model, matrix, precision)]); right = "compute" if far > 0 else "memory"
    for d in (r["device"], "all"):
        t = tally[d]; o = 0 if abs(far) > 1 else 3
        t[o] += 1; t[o + 1] += r["registry_bound"] == right; t[o + 2] += r["c1_bound"] == right
declared = {r["device"]: r for r in read(C / "label_summary.csv") if r["variant"] == "all"}
for d, t in tally.items():
    assert t[0] == int(declared[d]["n"]) and t[1] == round(t[0] * float(declared[d]["registry_agree_share"])), d
cols = ("points_far", "registry_right_far", "measured_inputs_right_far", "points_near", "registry_right_near", "measured_inputs_right_near")
write(K / "labels.csv", [{"device": NAMES.get(d, d), **dict(zip(cols, tally[d]))} for d in [*NAMES, "all"]])
ps = [r for r in read(C / "power_split.csv") if r["variant"] == "all" and (r["quantity"] == "eta" or r["detail"] == "read/2^34")]
write(K / "a100_power_limits.csv", [{"power_limit_w": r["power_limit_w"], "quantity": "efficiency " + r["detail"] if r["quantity"] == "eta" else "read bandwidth, GB/s", "cards": r["instances"], "median": num(r["median"]), "min": num(r["min"]), "max": num(r["max"])} for r in ps])
n = defaultdict(int); cards = []
for r in sorted(read(C / "instances.csv"), key=lambda r: (list(NAMES).index(r["device"]), r["instance"].split("-")[2], r["instance"])):
    n[r["device"]] += 1
    cards.append({"card": f"{NAMES[r['device']]}-{n[r['device']]}", "provider": {"runpod": "RunPod", "runware": "Runware"}[r["provider"]], "power_limit_w": round(int(r["power_limit_mw"]) / 1000), "driver": r["driver"],
        "timed_points": r["timed_points"], "flagged_share": num(r["flagged_share"], 2), "power_cap_share": num(r["power_cap_share_mean"], 2), "max_temp_c": num(r["temp_c_max"], 4)})
write(K / "cards.csv", cards)
V = {"V0": "as shipped", "V1": "time per layer", "V1h": "time per layer, 0.086 ms", "V2": "time per layer and uBenchX bandwidth", "V3": "V2 with efficiency fitted on serving data", "V4": "time per layer and kernel-measured inputs", "S1": "V3 with prefill interference"}
M = {"ttft_ms": "TTFT", "tpot_ms": "TPOT", "tput_per_gpu": "throughput per GPU"}
yes = lambda x: x.strip().lower() in ("true", "1")
v4 = [r for r in read(V4 / "v4_results.csv") if r["variant"] == "V4" and r["set"] == "primary" and not yes(r["calibration"]) and not yes(r["memory_limited"])]
ids = {r["config_id"] for r in v4}; pool = v4 + [r for r in read(A / "results.csv") if r["config_id"] in ids and r["variant"] in ("V0", "V1", "V2", "V3")]
head = {(r["metric"], r["variant"]): r for r in read(V4 / "v4_headline.csv")}; rows = []
for m in ("tpot_ms", "tput_per_gpu", "ttft_ms"):
    for v in ("V0", "V1", "V2", "V3", "V4"):
        for name, keep in (("all", lambda c: True), ("up to 16", lambda c: c <= 16), ("from 32", lambda c: c >= 32)):
            x = [float(r[m + "_ratio"]) for r in pool if r["variant"] == v and keep(int(r["conc"])) and not (m == "ttft_ms" and yes(r["trt_batch_wait"]))]
            g, e = math.exp(st.fmean(map(math.log, x))), st.median(abs(y - 1) for y in x)
            if name == "all" and (m, v) in head: assert abs(g / float(head[m, v]["gmean_ratio"]) - 1) < 1e-6 and abs(e - float(head[m, v]["median_abs_error"])) < 1e-6
            rows.append({"metric": M[m], "variant": v, "inputs": V[v], "concurrency": name, "rows": len(x), "predicted_over_measured": num(g, 4), "median_abs_error": num(e, 4), "share_within_25pct": num(sum(abs(y - 1) <= .25 for y in x) / len(x), 4)})
write(S / "kernel_inputs.csv", rows)
su = [r for r in read(A / "summary.csv") if (r["set"] == "primary" and r["grouping"] in ("all", "conc", "device_engine", "excluded")) or (r["set"] == "secondary" and r["grouping"] == "tp")]
write(S / "summary.csv", [{"metric": M[r["metric"]], "variant": r["variant"], "inputs": V[r["variant"]], "grouping": {"conc": "concurrency", "device_engine": "device and engine", "excluded": "left out", "tp": "GPUs"}.get(r["grouping"], r["grouping"]), "group": r["group"], "rows": r["n"], "predicted_over_measured": num(r["gmean_ratio"], 4), "median_abs_error": num(r["median_abs_error"], 4), "share_within_10pct": num(r["share_within_10pct"], 4), "share_within_25pct": num(r["share_within_25pct"], 4)} for r in su])
for d in NAMES:
    a = sorted((float(r["registry_knee_m"]) / float(r["knee_m_median"]), float(r["c1_knee_m"]) / float(r["knee_m_median"])) for r in kn if r["device"] == d)
    print("knee", d, len(a), round(st.median(x for x, _ in a), 4), round(st.median(y for _, y in a), 4))
