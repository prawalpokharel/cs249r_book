"""Measure what one GPU's HBM delivers to decode-shaped GEMMs, a copy and a sum, on every GPU.

    python bandwidth.py --plan PLAN --out RESULT.json [--gpus 8]

For each model and TP degree in the plan, each layer weight matrix one rank holds
(fused QKV, attention output, fused gate and up, down, and the vocabulary shard of
the LM head) is multiplied by an fp16 activation of each declared batch. The weight
is rotated over enough copies that one pass reads more than ``rotate_bytes``, so it
cannot sit in L2. Achieved bandwidth is weight bytes over time. Each GPU also does a
device-to-device copy of ``copy_bytes`` and the first test's ``sum()`` over 4 GiB.
Times are CUDA-event medians over ``repeats`` passes after one warm pass.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import statistics
from pathlib import Path

# hidden, intermediate, attention heads, KV heads, head size, vocabulary
SHAPES = {"llama31_8b": (4096, 14336, 32, 8, 128, 128256), "llama31_70b": (8192, 28672, 64, 8, 128, 128256)}
DEGREES = (1, 2, 4, 8)


def weight_shapes(model: str, k: int) -> dict[str, tuple[int, int]]:
    """(out, in) of each weight one of k ranks holds, as vLLM shards a Llama layer and the LM head."""
    hidden, inter, heads, kv, head, vocab = SHAPES[model]
    return {"qkv": ((heads + 2 * kv) * head // k, hidden), "o": (hidden, heads * head // k),
            "gate_up": (2 * inter // k, hidden), "down": (hidden, inter // k), "lm_head": (math.ceil(vocab / k), hidden)}


def _median_ms(torch, fn, repeats: int) -> float:
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _gemm(torch, rows: int, cols: int, batches: list[int], section: dict) -> list[dict]:
    weight_bytes = rows * cols * 2
    copies = max(2, math.ceil(section["rotate_bytes"] / weight_bytes))
    weights = [torch.randn(rows, cols, device="cuda", dtype=torch.float16) for _ in range(copies)]
    out = []
    for batch in batches:
        x = torch.randn(batch, cols, device="cuda", dtype=torch.float16)
        ms = _median_ms(torch, lambda: [torch.nn.functional.linear(x, w) for w in weights], section["repeats"])
        ms /= copies
        out.append({"batch": batch, "rows": rows, "cols": cols, "copies": copies, "ms": ms,
                    "gb_per_s": weight_bytes / (ms / 1000.0) / 1e9})
    return out


def _copy(torch, nbytes: int, repeats: int) -> dict:
    src = torch.empty(nbytes // 2, device="cuda", dtype=torch.float16)
    dst = torch.empty_like(src)
    ms = _median_ms(torch, lambda: dst.copy_(src), repeats)
    return {"bytes": nbytes, "ms": ms, "read_plus_write_gb_per_s": 2 * nbytes / (ms / 1000.0) / 1e9}


def _sum(torch, nbytes: int, repeats: int) -> dict:
    read = torch.ones(nbytes // 2, device="cuda", dtype=torch.float16)
    ms = _median_ms(torch, lambda: read.sum(), repeats)
    return {"bytes": nbytes, "ms": ms, "gb_per_s": nbytes / (ms / 1000.0) / 1e9}


def gpu_probe(torch, device: int, section: dict, models: list[str]) -> dict:
    torch.cuda.set_device(device)
    out = {"device": device, "name": torch.cuda.get_device_name(device), "gemm": []}
    for model in models:
        for k in DEGREES:
            for label, (rows, cols) in weight_shapes(model, k).items():
                for row in _gemm(torch, rows, cols, section["gemm_batches"], section):
                    out["gemm"].append({"model": model, "tp": k, "weight": label, **row})
                torch.cuda.empty_cache()
    out["copy"] = _copy(torch, section["copy_bytes"], section["repeats"])
    torch.cuda.empty_cache()
    out["sum"] = _sum(torch, 4 * 2**30, section["repeats"])
    torch.cuda.empty_cache()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=8)
    args = parser.parse_args(argv)
    import torch

    plan = json.loads(args.plan.read_text())
    section = plan["bandwidth"]
    libraries = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                 if any(key in (d.metadata["Name"] or "").lower() for key in ("cublas", "cuda-runtime"))}
    result = {"torch": torch.__version__, "cuda": torch.version.cuda, "libraries": libraries,
              "gpus": [gpu_probe(torch, d, section, list(SHAPES)) for d in range(args.gpus)]}
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
