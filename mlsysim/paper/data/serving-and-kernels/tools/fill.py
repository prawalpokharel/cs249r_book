"""Fills the README tables from the CSV files."""
import csv
from pathlib import Path
T0 = Path(__file__).resolve().parent
D = T0.parent / "mlsysim/paper/data"
read = lambda p: list(csv.DictReader(open(D / p, encoding="utf-8")))
pc = lambda x: f"{100 * float(x):.0f}%" if float(x) >= .0995 else f"{100 * float(x):.1f}%"
bw = read("gpu-kernels/bandwidth.csv"); cr = {(r["device"], r["precision"]): r for r in read("gpu-kernels/compute_rates.csv")}
def eff(d, p):
    r = cr.get((d, p)); return "n/a" if r is None else f"{float(r['efficiency']):.2f}" if r["efficiency"] else "no entry"
T = {"@TABLE1@": [f"| {r['device']} | {r['cards']} | {float(r['read_gbs']):,.0f} | {pc(r['read_over_registry'])} | " + " | ".join(eff(r["device"], p) for p in ("fp32", "tf32", "bf16", "fp8")) + " |" for r in bw]}
pe = {(r["group"], r["prediction"]): r for r in read("gpu-kernels/prediction_errors.csv") if r["device"] == "all"}
order = ["matrix multiply, M up to 16", "matrix multiply, M 32 to 768", "matrix multiply, M from 1,024", "prefill attention", "decode attention"]
T["@TABLE2@"] = [f"| {g[0].upper() + g[1:]} | {int(pe[(g, 'registry')]['points']):,} | {pc(pe[(g, 'registry')]['median_abs_error'])} | {pc(pe[(g, 'measured inputs')]['median_abs_error'])} |" for g in order]
ap = {(r["power_limit_w"], r["quantity"]): r for r in read("gpu-kernels/a100_power_limits.csv")}
T["@TABLE3@"] = [f"| {w} W | {ap[(w, 'efficiency fp32')]['cards']} | {float(ap[(w, 'read bandwidth, GB/s')]['median']):,.0f} | " + " | ".join(f"{float(ap[(w, 'efficiency ' + p)]['median']):.2f}" for p in ("fp32", "tf32", "fp16", "bf16")) + " |" for w in ("400", "500")]
su = {(r["variant"], r["metric"]): r for r in read("public-serving/summary.csv") if r["grouping"] == "all"}
L = {"V0": "As shipped", "V1": "With the time per layer", "V2": "And uBenchX bandwidth", "V3": "And efficiency fitted on serving data", "S1": "And the prefills between decode steps"}
T["@TABLE4@"] = [f"| {n} | {float(su[(v, 'TPOT')]['predicted_over_measured']):.2f} | {pc(su[(v, 'TPOT')]['median_abs_error'])} | {float(su[(v, 'TTFT')]['predicted_over_measured']):.2f} | {pc(su[(v, 'TTFT')]['median_abs_error'])} |" for v, n in L.items()]
nv = {(r["metric"], r["variant"]): r for r in read("public-serving/kernel_inputs.csv") if r["concurrency"] == "all"}
T["@TABLE5@"] = [f"| {m[0].upper() + m[1:]} | {nv[(m, 'V2')]['rows']} | " + " | ".join(pc(nv[(m, v)]["median_abs_error"]) for v in ("V0", "V1", "V2", "V3", "V4")) + " |" for m in ("TPOT", "throughput per GPU", "TTFT")]
for p in ("gpu-kernels", "public-serving"):
    f = D / p / "README.md"; s = (T0 / f"{p}.template.md").read_text(encoding="utf-8")
    for k, v in T.items(): s = s.replace(k, "\n".join(v))
    f.write_text(s, encoding="utf-8")
