"""The measurement points of part C, with the work and traffic each one counts.

plan.json declares the grid. This module expands it into points with stable ids,
so the GPU suite, the predictions and the analysis all read the same list. It
needs only the standard library.

Counting rules (PLAN-C.md, "Counting rules"):
- GEMM work is 2*M*N*K FLOPs. Traffic is input, weight and output each moved
  once: M*K*a + K*N*w + M*N*o bytes. fp8 inputs are 1 byte and the fp8 output
  is bf16 (2 bytes).
- Causal prefill attention does 4*B*H*S*(S/2)*d FLOPs, with S/2 keys per query.
  Q, K, V and O are each moved once, with K and V sized by the KV head count.
- Decode attention does 4*B*H*L*d FLOPs. It reads the K and V cache once and
  moves Q and O once.
- A bandwidth point moves the bytes its kernel touches: read reads n elements,
  copy reads and writes n, triad reads two arrays of n and writes one.

Cold-cache copies (copies_needed) are sized from `operand_bytes`, the bytes of the
tensors the suite rotates. GEMM inputs, weights and outputs all rotate. SDPA
allocates its output on every call, so an attention point rotates Q, K and V only.
"""

from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN_PATH = os.environ.get("MLSYSIM_C_PLAN", os.path.join(HERE, "plan.json"))

FP8_OUT_BYTES = 2  # the fp8 GEMM writes bf16


def load_plan(path: str | None = None) -> dict:
    with open(path or PLAN_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def pass_order(plan: dict, pass_number: int) -> list[str]:
    """Units of one pass (1-based), the declared list rotated left by a fixed step."""
    units = list(plan["units"])
    if pass_number < 1 or pass_number > plan["passes"]:
        raise ValueError(f"pass {pass_number} is outside 1..{plan['passes']}")
    step = round(len(units) / plan["passes"])
    shift = ((pass_number - 1) * step) % len(units)
    return units[shift:] + units[:shift]


def model_matrices(model: dict) -> dict[str, tuple[int, int]]:
    """(N, K) of each per-layer weight matrix. The weight is stored as (N, K) and applied as x @ W.T."""
    hidden, inter, d = model["hidden"], model["intermediate"], model["head_dim"]
    qkv = (model["heads"] + 2 * model["kv_heads"]) * d
    return {
        "qkv": (qkv, hidden),
        "o": (hidden, model["heads"] * d),
        "gate_up": (2 * inter, hidden),
        "down": (hidden, inter),
    }


def param_count(model: dict) -> int:
    """Parameters of a Llama-3 model from its config: untied embeddings, layers and norms."""
    hidden = model["hidden"]
    per_layer = sum(n * k for n, k in model_matrices(model).values()) + 2 * hidden
    return model["layers"] * per_layer + 2 * model["vocab"] * hidden + hidden


def element_bytes(plan: dict, precision: str) -> int:
    return plan["dtype_bytes"][precision]


def _gemm_bytes(plan: dict, precision: str, m: int, n: int, k: int) -> int:
    e = element_bytes(plan, precision)
    out = FP8_OUT_BYTES if precision.startswith("fp8") else e
    return m * k * e + k * n * e + m * n * out


def _point(**fields) -> dict:
    fields.setdefault("warm", False)
    fields["operand_bytes"] = fields.get("operand_bytes", fields["bytes"])
    return fields


def device_precisions(plan: dict, device_key: str, precisions: list[str]) -> list[str]:
    """Drop fp8 precisions on a device without fp8 units."""
    has_fp8 = plan["devices"][device_key]["fp8"]
    return [p for p in precisions if has_fp8 or not p.startswith("fp8")]


def points(plan: dict, unit: str, device_key: str) -> list[dict]:
    """All points of one unit on one device, in the order the suite runs them."""
    if device_key not in plan["devices"]:
        raise KeyError(f"unknown device {device_key!r}")
    kind, *rest = unit.split(":")
    if kind == "bandwidth":
        return _bandwidth_points(plan)
    if kind == "babelstream":
        return _babelstream_points(plan)
    if kind == "gemm_square":
        return _square_points(plan, device_key)
    if kind == "gemm_shapes":
        model_key, precision = rest
        if precision not in device_precisions(plan, device_key, [precision]):
            return []
        return _shape_points(plan, model_key, precision)
    if kind == "attention_prefill":
        return _prefill_points(plan)
    if kind == "attention_decode":
        return _decode_points(plan)
    raise ValueError(f"unknown unit {unit!r}")


def all_points(plan: dict, device_key: str) -> list[dict]:
    return [p for unit in plan["units"] for p in points(plan, unit, device_key)]


def _bandwidth_points(plan: dict) -> list[dict]:
    spec = plan["bandwidth"]
    e = element_bytes(plan, spec["dtype"])
    out = []
    for kernel, arrays in spec["kernels"].items():
        for log2 in spec["touched_bytes_log2"]:
            touched = 2**log2
            elements = touched // (arrays * e)
            out.append(_point(id=f"bw/{kernel}/2^{log2}", unit="bandwidth", kind="bandwidth", kernel=kernel,
                              precision=spec["dtype"], elements=elements, arrays=arrays, flops=0,
                              bytes=elements * arrays * e, warm=True))
    return out


def _babelstream_points(plan: dict) -> list[dict]:
    spec = plan["bandwidth"]["babelstream"]
    out = []
    for kernel, arrays in (("Copy", 2), ("Mul", 2), ("Add", 3), ("Triad", 3), ("Dot", 2)):
        for log2 in spec["array_elements_log2"]:
            elements = 2**log2
            out.append(_point(id=f"bs/{kernel}/2^{log2}", unit="babelstream", kind="babelstream", kernel=kernel,
                              precision="fp64", elements=elements, arrays=arrays, flops=0,
                              bytes=elements * arrays * 8, warm=True))
    return out


def _square_points(plan: dict, device_key: str) -> list[dict]:
    spec = plan["gemm_square"]
    out = []
    for precision in device_precisions(plan, device_key, spec["precisions"]):
        for n in spec["sizes"]:
            out.append(_point(id=f"sq/{precision}/{n}", unit="gemm_square", kind="gemm", precision=precision,
                              m=n, n=n, k=n, flops=2 * n**3, bytes=_gemm_bytes(plan, precision, n, n, n)))
    return out


def _shape_points(plan: dict, model_key: str, precision: str) -> list[dict]:
    spec = plan["gemm_shapes"]
    matrices = model_matrices(plan["models"][model_key])
    out = []
    for name in spec["matrices"]:
        n, k = matrices[name]
        for m in spec["m_values"]:
            temps = ["cold", "warm"] if m <= spec["warm_max_m"] else ["cold"]
            for temp in temps:
                out.append(_point(id=f"mm/{model_key}/{name}/{precision}/M{m}/{temp}",
                                  unit=f"gemm_shapes:{model_key}:{precision}", kind="gemm", model=model_key,
                                  matrix=name, precision=precision, m=m, n=n, k=k, flops=2 * m * n * k,
                                  bytes=_gemm_bytes(plan, precision, m, n, k), warm=temp == "warm"))
    return out


def _prefill_points(plan: dict) -> list[dict]:
    spec = plan["attention"]
    b = spec["prefill_batch"]
    out = []
    for model_key, model in plan["models"].items():
        h, hkv, d = model["heads"], model["kv_heads"], model["head_dim"]
        for dtype in spec["dtypes"]:
            e = element_bytes(plan, dtype)
            for s in spec["prefill_seq"]:
                out.append(_point(id=f"ap/{model_key}/{dtype}/S{s}", unit="attention_prefill", kind="attention_prefill",
                                  model=model_key, precision=dtype, batch=b, seq=s, heads=h, kv_heads=hkv, head_dim=d,
                                  flops=4 * b * h * s * (s // 2) * d, bytes=(2 * h + 2 * hkv) * b * s * d * e,
                                  operand_bytes=(h + 2 * hkv) * b * s * d * e))
    return out


def _decode_points(plan: dict) -> list[dict]:
    spec = plan["attention"]
    dtype = spec["decode_dtype"]
    e = element_bytes(plan, dtype)
    out = []
    for model_key, model in plan["models"].items():
        h, hkv, d = model["heads"], model["kv_heads"], model["head_dim"]
        for b in spec["decode_batch"]:
            for length in spec["decode_context"]:
                out.append(_point(id=f"ad/{model_key}/{dtype}/B{b}/L{length}", unit="attention_decode",
                                  kind="attention_decode", model=model_key, precision=dtype, batch=b, context=length,
                                  heads=h, kv_heads=hkv, head_dim=d, flops=4 * b * h * length * d,
                                  bytes=2 * b * hkv * length * d * e + 2 * b * h * d * e,
                                  operand_bytes=2 * b * hkv * length * d * e + b * h * d * e))
    return out


def copies_needed(operand_bytes: int, l2_bytes: int, cold_factor: float, warm: bool) -> int:
    """Copies of a point's operands to cycle through so each iteration reads from HBM.

    One copy when the point is timed warm or its operands already exceed cold_factor times L2.
    Otherwise the fewest copies whose total is strictly larger than cold_factor times L2.
    """
    if warm or operand_bytes <= 0 or operand_bytes > cold_factor * l2_bytes:
        return 1
    return math.floor(cold_factor * l2_bytes / operand_bytes) + 1


def fits(operand_bytes: int, copies: int, total_memory: int, fraction: float) -> bool:
    """The skip rule: a point runs only if its tensors use at most `fraction` of device memory."""
    return operand_bytes * copies <= fraction * total_memory


def unit_names(plan: dict) -> list[str]:
    return list(plan["units"])
