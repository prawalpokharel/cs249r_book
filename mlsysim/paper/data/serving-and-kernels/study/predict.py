#!/usr/bin/env python3
"""MLSys·im predictions for every serving configuration listed in plan.json.

This script reads plan.json and the uBenchX bandwidth files of the snapshot. It never
reads a serving measurement, so its output cannot be tuned to them.

Usage: python3 predict.py PLAN SNAPSHOT_DIR OUT_CSV

For a configuration with input length L_in, output length L_out, concurrency C and
tensor-parallel degree k (all from the plan):

* n_in and n_out are the mean request lengths. The client draws each length uniformly
  from the integers int(0.8 L) to L, so the mean is (int(0.8 L) + L) / 2.
* TPOT is MLSys·im's decode step (engine/solvers/_decode.py, the helper ServingModel
  uses) at batch C and mean context n_in + n_out / 2, with compute and memory terms
  divided by k as in paper/data/gpu-tp-decode, plus layers x layer time.
* TTFT is ServingModel's prefill pass (engine/solvers/serving.py, _prefill_time) for
  one request of n_in tokens, with the pass split ideally over k devices and the
  device's dispatch time added once.
* Throughput per GPU replays the client's closed loop: 10 C requests with lengths drawn
  as the client draws them, each taking TTFT + (output - 1) x TPOT, sent in order to
  the first free of C slots. It is the drawn tokens over the time the last request
  ends, divided by k, averaged over draws with fixed seeds.
* memory_limited is true when the weights plus the KV cache of C requests at full
  length (L_in + L_out) exceed 0.9 of the k devices' memory.
"""

import csv
import heapq
import json
import math
import pathlib
import random
import sys

FIELDS = ["config_id", "variant", "device", "engine", "tp", "isl", "osl", "conc", "n_in", "n_out",
          "efficiency", "bandwidth_gbs", "layer_ms", "decode_compute_ms", "decode_memory_ms",
          "decode_bound", "memory_limited", "tpot_ms", "ttft_ms", "e2el_s", "tput_per_gpu"]
LOOP_DRAWS = 10
MEMORY_FRACTION = 0.9


def mean_length(target):
    """Mean of the uniform integer draw from int(0.8 * target) to target."""
    return (int(target * 0.8) + target) / 2.0


def configs(plan):
    """Every (device, engine, tp, isl, osl, conc) the plan lists, in a fixed order."""
    out = []
    for block in plan["configurations"]:
        for tp in block["tp"]:
            for isl, osl in plan["sequences"]:
                for conc in block["conc"]:
                    out.append({"device": block["device"], "engine": block["engine"], "tp": tp,
                                "isl": isl, "osl": osl, "conc": conc})
    for c in out:
        c["config_id"] = f"{c['device']}-{c['engine']}-tp{c['tp']}-{c['isl']}-{c['osl']}-c{c['conc']}"
    return out


def ubench_bandwidth_gbs(snapshot, file_name):
    """Bandwidth of the largest transfer size in one uBenchX mem-bw response, in GB/s."""
    data = json.loads((pathlib.Path(snapshot) / file_name).read_text())
    rows = data["gpus"][0]["rows"]
    return float(max(rows, key=lambda r: r["bytes"])["bandwidthGbps"])


def closed_loop_tput(ttft_ms, tpot_ms, isl, osl, conc, tp, draws=LOOP_DRAWS):
    """Tokens per second per GPU of the client's closed loop, averaged over seeded draws."""
    total = 0.0
    for seed in range(draws):
        rng = random.Random(seed)
        requests = 10 * conc
        ins = [rng.randint(int(0.8 * isl), isl) for _ in range(requests)]
        outs = [rng.randint(int(0.8 * osl), osl) for _ in range(requests)]
        slots = [0.0] * conc
        end = 0.0
        for n_out in outs:
            start = heapq.heappop(slots)
            finish = start + ttft_ms + (n_out - 1) * tpot_ms
            end = max(end, finish)
            heapq.heappush(slots, finish)
        total += (sum(ins) + sum(outs)) / (end / 1000.0) / tp
    return total / draws


class Predictor:
    """Wraps the MLSys·im calls so tests and the analysis use the same arithmetic."""

    def __init__(self, plan):
        from mlsysim.core.units import resolve_precision
        from mlsysim.engine.solvers._decode import decode_step
        from mlsysim.engine.solvers.serving import _prefill_time

        from mlsysim import Q_, Hardware, Models

        self.plan = plan
        self.Q_ = Q_
        self.decode_step = decode_step
        self.prefill_time = _prefill_time
        self.model = getattr(Models.Language, plan["model"]["registry"])
        self.precision, self.bpe = resolve_precision(plan["model"]["precision"])
        self.hardware = {key: getattr(Hardware.Cloud, dev["registry"]) for key, dev in plan["devices"].items()}

    def device(self, key, bandwidth_gbs=None):
        hw = self.hardware[key]
        if bandwidth_gbs is None:
            return hw
        memory = hw.memory.model_copy(update={"bandwidth": self.Q_(bandwidth_gbs, "GB/s")})
        return hw.model_copy(update={"memory": memory})

    def memory_limited(self, config):
        hw = self.hardware[config["device"]]
        weights = self.model.size_in_bytes(self.bpe).m_as("B")
        kv = self.model.get_kv_cache_size(seq_len=config["isl"] + config["osl"], batch_size=config["conc"],
                                          precision=self.bpe).m_as("B")
        return weights + kv > MEMORY_FRACTION * config["tp"] * hw.memory.capacity.m_as("B")

    def predict(self, config, efficiency, layer_ms, bandwidth_gbs=None, tput=True):
        hw = self.device(config["device"], bandwidth_gbs)
        k, conc = config["tp"], config["conc"]
        n_in, n_out = mean_length(config["isl"]), mean_length(config["osl"])
        context = n_in + n_out / 2.0
        kv = self.model.get_kv_cache_size(seq_len=context, batch_size=conc, precision=self.bpe)
        step = self.decode_step(self.model, hw, batch_size=conc, context_tokens=context,
                                precision=self.precision, bytes_per_element=self.bpe, kv_bytes=kv,
                                efficiency=efficiency, layer_overhead_ms=0.0)
        compute, memory = step.compute.m_as("ms") / k, step.memory.m_as("ms") / k
        tpot = max(compute, memory) + self.model.layers * layer_ms
        total, _ = self.prefill_time(self.model, hw, weights=self.model.size_in_bytes(self.bpe),
                                     precision=self.precision, efficiency=efficiency,
                                     seq_len=int(round(n_in)), batch_size=1, causal=True)
        dispatch = hw.dispatch_tax.m_as("ms")
        ttft = (total.m_as("ms") - dispatch) / k + dispatch
        result = {"n_in": n_in, "n_out": n_out, "efficiency": efficiency,
                  "bandwidth_gbs": hw.memory.bandwidth.m_as("GB/s"), "layer_ms": layer_ms,
                  "decode_compute_ms": compute, "decode_memory_ms": memory,
                  "decode_bound": "compute" if compute >= memory else "memory",
                  "memory_limited": self.memory_limited(config),
                  "tpot_ms": tpot, "ttft_ms": ttft, "e2el_s": (ttft + (n_out - 1.0) * tpot) / 1000.0}
        if tput:
            result["tput_per_gpu"] = closed_loop_tput(ttft, tpot, config["isl"], config["osl"], conc, k)
        return result


def variant_inputs(plan, snapshot, variant, device):
    """(efficiency, layer time in ms, bandwidth in GB/s or None) for one blind variant."""
    spec = plan["variants"][variant]
    bandwidth = None
    if spec["bandwidth"] == "ubenchx":
        bandwidth = ubench_bandwidth_gbs(snapshot, plan["devices"][device]["ubenchx_file"])
    return spec["efficiency"], spec["layer_ms"], bandwidth


def blind_rows(plan, snapshot, predictor):
    rows = []
    for config in configs(plan):
        for variant in plan["blind_variants"]:
            efficiency, layer_ms, bandwidth = variant_inputs(plan, snapshot, variant, config["device"])
            result = predictor.predict(config, efficiency, layer_ms, bandwidth)
            if not all(math.isfinite(v) for v in result.values() if isinstance(v, float)):
                raise ValueError(f"non-finite prediction for {config['config_id']} {variant}")
            rows.append({**{k: config[k] for k in ("config_id", "device", "engine", "tp", "isl", "osl", "conc")},
                         "variant": variant, **result})
    return rows


def main(argv):
    if len(argv) != 4:
        sys.exit("usage: predict.py PLAN SNAPSHOT_DIR OUT_CSV")
    plan = json.loads(pathlib.Path(argv[1]).read_text())
    rows = blind_rows(plan, argv[2], Predictor(plan))
    with open(argv[3], "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"{len(rows)} predictions written to {argv[3]}")


if __name__ == "__main__":
    main(sys.argv)
