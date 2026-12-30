"""Operands and the timed call of every point kind.

A builder returns (fn, tensors, context). fn(i) runs the point once on operand copy i.
context is None or a callable that returns a context manager, which the timer enters
once around the whole point (the pinned SDPA backends).
Inputs are drawn from a fixed-seed normal distribution, because GEMM power depends
on the data. Weights are stored as (N, K) and applied as x @ W.T, as nn.Linear does.
fp8 uses e4m3 operands, per-tensor float32 scales and a bf16 output.
"""

from __future__ import annotations

import zlib

DTYPES = {"fp32": "float32", "tf32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def point_seed(plan_seed: int, point_id: str, copy: int) -> int:
    return (plan_seed + zlib.crc32(f"{point_id}#{copy}".encode())) & 0x7FFFFFFF


def set_math_flags(torch, precision: str | None = None) -> dict:
    """The declared math flags. tf32 is on only for tf32 points."""
    tf32 = precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    return {"allow_tf32": tf32, "fp16_reduced_precision_reduction": True, "bf16_reduced_precision_reduction": True}


class Builder:
    def __init__(self, torch, device: str, plan: dict):
        self.torch = torch
        self.device = device
        self.plan = plan
        self.seed = plan["timing"]["seed"]
        fp8 = plan["fp8"]
        self.fp8_fast = fp8["primary_fast_accum"]

    # ------------------------------------------------------------------ data
    def _normal(self, shape, dtype_name: str, point_id: str, copy: int):
        torch = self.torch
        gen = torch.Generator(device=self.device)
        gen.manual_seed(point_seed(self.seed, point_id, copy))
        dtype = getattr(torch, DTYPES.get(dtype_name, dtype_name))
        # normal_ fills in place, so a 16 GiB bf16 tensor needs no float32 temporary
        return torch.empty(*shape, device=self.device, dtype=dtype).normal_(generator=gen)

    def _fp8(self, shape, point_id: str, copy: int):
        return self._normal(shape, "bf16", point_id, copy).to(self.torch.float8_e4m3fn)

    # ----------------------------------------------------------------- kinds
    def build(self, point: dict, copies: int):
        kind = point["kind"]
        if kind == "bandwidth":
            return (*self._bandwidth(point), None)
        if kind == "gemm":
            return (*self._gemm(point, copies), None)
        if kind == "attention_prefill":
            return self._attention(point, copies, prefill=True)
        if kind == "attention_decode":
            return self._attention(point, copies, prefill=False)
        raise ValueError(f"no builder for kind {kind!r}")

    def _bandwidth(self, point: dict):
        torch = self.torch
        n = point["elements"]
        pid = point["id"]
        kernel = point["kernel"]
        b = self._normal((n,), point["precision"], pid, 0)
        if kernel == "read":
            def fn(_i):
                return torch.sum(b, dtype=torch.float32)
            tensors = [b]
        elif kernel == "copy":
            a = torch.empty_like(b)

            def fn(_i):
                a.copy_(b)
            tensors = [a, b]
        elif kernel == "triad":
            a = torch.empty_like(b)
            c = self._normal((n,), point["precision"], pid, 1)

            def fn(_i):
                torch.add(b, c, alpha=2.0, out=a)
            tensors = [a, b, c]
        else:
            raise ValueError(f"unknown bandwidth kernel {kernel!r}")
        return fn, tensors

    def _gemm(self, point: dict, copies: int):
        torch = self.torch
        m, n, k = point["m"], point["n"], point["k"]
        precision, pid = point["precision"], point["id"]
        set_math_flags(torch, precision)
        if precision.startswith("fp8"):
            fast = self.fp8_fast if precision == "fp8" else False
            xs = [self._fp8((m, k), pid + "/x", c) for c in range(copies)]
            ws = [self._fp8((n, k), pid + "/w", c) for c in range(copies)]
            one = torch.ones((), device=self.device, dtype=torch.float32)
            outs = [torch.empty((m, n), device=self.device, dtype=torch.bfloat16) for _ in range(copies)]

            def fn(i):
                return torch._scaled_mm(xs[i], ws[i].t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16,
                                        use_fast_accum=fast, out=outs[i])
            return fn, xs + ws + outs + [one]
        xs = [self._normal((m, k), precision, pid + "/x", c) for c in range(copies)]
        ws = [self._normal((n, k), precision, pid + "/w", c) for c in range(copies)]
        outs = [torch.empty((m, n), device=self.device, dtype=xs[0].dtype) for _ in range(copies)]

        def fn(i):
            return torch.matmul(xs[i], ws[i].t(), out=outs[i])
        return fn, xs + ws + outs

    def _sdpa_context(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if self.device != "cuda":
            return sdpa_kernel([SDPBackend.MATH])
        order = [getattr(SDPBackend, name) for name in self.plan["attention"]["backend_order"]]
        return sdpa_kernel(order, set_priority=True)

    def _attention(self, point: dict, copies: int, prefill: bool):
        import torch.nn.functional as F

        b, h, hkv, d = point["batch"], point["heads"], point["kv_heads"], point["head_dim"]
        precision, pid = point["precision"], point["id"]
        q_len = point["seq"] if prefill else 1
        kv_len = point["seq"] if prefill else point["context"]
        qs = [self._normal((b, h, q_len, d), precision, pid + "/q", c) for c in range(copies)]
        ks = [self._normal((b, hkv, kv_len, d), precision, pid + "/k", c) for c in range(copies)]
        vs = [self._normal((b, hkv, kv_len, d), precision, pid + "/v", c) for c in range(copies)]

        def fn(i):
            return F.scaled_dot_product_attention(qs[i], ks[i], vs[i], is_causal=prefill, enable_gqa=True)
        # sdpa_kernel is a one-shot context manager, so the timer gets a factory
        return fn, qs + ks + vs, self._sdpa_context


def functional_checks(torch, device: str, has_fp8: bool) -> dict:
    """Small correctness checks run before any timing: bf16 GEMM, fp8 GEMM and SDPA."""
    import torch.nn.functional as F

    checks = {}
    gen = torch.Generator(device=device)
    gen.manual_seed(1)
    a = torch.randn(512, 512, generator=gen, device=device, dtype=torch.float32)
    w = torch.randn(512, 512, generator=gen, device=device, dtype=torch.float32)
    ref = (a.double() @ w.double().t())
    scale = ref.abs().max().item()
    try:
        got = (a.bfloat16() @ w.bfloat16().t()).double()
        checks["bf16_gemm_rel_err"] = (got - ref).abs().max().item() / scale
        checks["bf16_gemm_ok"] = checks["bf16_gemm_rel_err"] < 2e-2
    except Exception as error:
        checks.update(bf16_gemm_ok=False, bf16_gemm_error=f"{type(error).__name__}: {error}"[:300])
    if has_fp8:
        try:
            a8, w8 = a.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn)
            one = torch.ones((), device=device, dtype=torch.float32)
            got = torch._scaled_mm(a8, w8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16).double()
            ref8 = a8.float().double() @ w8.float().double().t()
            checks["fp8_gemm_rel_err"] = (got - ref8).abs().max().item() / ref8.abs().max().item()
            checks["fp8_gemm_ok"] = checks["fp8_gemm_rel_err"] < 2e-2
        except Exception as error:
            checks.update(fp8_gemm_ok=False, fp8_gemm_error=f"{type(error).__name__}: {error}"[:300])
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        q = torch.randn(1, 8, 256, 128, generator=gen, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 2, 256, 128, generator=gen, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 2, 256, 128, generator=gen, device=device, dtype=torch.bfloat16)
        with sdpa_kernel([SDPBackend.MATH]):
            ref_o = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True)
        backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
        with sdpa_kernel(backends if device == "cuda" else [SDPBackend.MATH], set_priority=device == "cuda"):
            got_o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        checks["sdpa_max_abs_err"] = (got_o.float() - ref_o).abs().max().item()
        checks["sdpa_ok"] = checks["sdpa_max_abs_err"] < 3e-2
    except Exception as error:
        checks.update(sdpa_ok=False, sdpa_error=f"{type(error).__name__}: {error}"[:300])
    return checks
