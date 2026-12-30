import math
import sys
from pathlib import Path

KERNELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNELS))

import grid  # noqa: E402

PLAN = grid.load_plan()


def test_model_shapes_match_meta_configs_and_registry_size():
    m8, m70 = PLAN["models"]["llama3_8b"], PLAN["models"]["llama3_70b"]
    assert grid.model_matrices(m8) == {"qkv": (6144, 4096), "o": (4096, 4096), "gate_up": (28672, 4096),
                                       "down": (4096, 14336)}
    assert grid.model_matrices(m70)["gate_up"] == (57344, 8192)
    # registry: Llama3_8B 8.03e9 and Llama3_70B 70.6e9 parameters
    assert abs(grid.param_count(m8) / 8.03e9 - 1) < 2e-3
    assert abs(grid.param_count(m70) / 70.6e9 - 1) < 2e-3


def test_point_ids_unique_and_fp8_only_where_supported():
    for device in PLAN["devices"]:
        ids = [p["id"] for p in grid.all_points(PLAN, device)]
        assert len(ids) == len(set(ids))
        has_fp8 = any("fp8" in i for i in ids)
        assert has_fp8 == PLAN["devices"][device]["fp8"]
    assert grid.points(PLAN, "gemm_shapes:llama3_8b:fp8", "a100") == []


def test_pass_order_is_a_rotation():
    first = grid.pass_order(PLAN, 1)
    assert first == PLAN["units"]
    for p in range(2, PLAN["passes"] + 1):
        order = grid.pass_order(PLAN, p)
        assert sorted(order) == sorted(first)
        assert order != first
    try:
        grid.pass_order(PLAN, PLAN["passes"] + 1)
    except ValueError:
        pass
    else:
        raise AssertionError("pass outside the plan accepted")


def test_counting_rules():
    sq = {p["id"]: p for p in grid.points(PLAN, "gemm_square", "h100")}
    p = sq["sq/fp8/4096"]
    assert p["flops"] == 2 * 4096**3
    assert p["bytes"] == 4096 * 4096 * (1 + 1 + 2)  # fp8 inputs, bf16 output
    assert sq["sq/bf16/4096"]["bytes"] == 3 * 4096 * 4096 * 2
    mm = {p["id"]: p for p in grid.points(PLAN, "gemm_shapes:llama3_70b:bf16", "h100")}
    q = mm["mm/llama3_70b/down/bf16/M8/cold"]
    assert (q["m"], q["n"], q["k"]) == (8, 8192, 28672)
    assert q["bytes"] == 8 * 28672 * 2 + 28672 * 8192 * 2 + 8 * 8192 * 2
    assert "mm/llama3_70b/down/bf16/M64/warm" in mm and "mm/llama3_70b/down/bf16/M96/warm" not in mm
    ap = {p["id"]: p for p in grid.points(PLAN, "attention_prefill", "h100")}["ap/llama3_70b/bf16/S4096"]
    assert ap["flops"] == 4 * 1 * 64 * 4096 * 2048 * 128
    assert ap["bytes"] == (2 * 64 + 2 * 8) * 4096 * 128 * 2
    ad = {p["id"]: p for p in grid.points(PLAN, "attention_decode", "h100")}["ad/llama3_8b/bf16/B4/L8192"]
    assert ad["flops"] == 4 * 4 * 32 * 8192 * 128
    assert ad["bytes"] == 2 * 4 * 8 * 8192 * 128 * 2 + 2 * 4 * 32 * 128 * 2


def test_bandwidth_points_touch_the_declared_bytes():
    for p in grid.points(PLAN, "bandwidth", "l4"):
        log2 = int(p["id"].split("^")[1])
        assert p["bytes"] <= 2**log2 and p["bytes"] > 0.99 * 2**log2
        assert p["warm"]


def test_copies_needed():
    l2 = 50 * 2**20
    assert grid.copies_needed(10 * 2**20, l2, 3.0, warm=True) == 1
    assert grid.copies_needed(200 * 2**20, l2, 3.0, warm=False) == 1
    for op in (1, 2**20, 7 * 2**20, 50 * 2**20, 75 * 2**20, 150 * 2**20):
        c = grid.copies_needed(op, l2, 3.0, warm=False)
        assert c * op > 3 * l2
        assert (c - 1) * op <= 3 * l2
    assert math.isclose(grid.copies_needed(150 * 2**20, l2, 3.0, warm=False), 2)


def test_fits():
    assert grid.fits(10, 2, 100, 0.8)
    assert not grid.fits(50, 2, 100, 0.8)


def test_attention_copies_count_only_rotated_tensors():
    ap = {p["id"]: p for p in grid.points(PLAN, "attention_prefill", "h100")}["ap/llama3_8b/bf16/S512"]
    assert ap["operand_bytes"] == (32 + 2 * 8) * 512 * 128 * 2  # Q, K, V
    assert ap["bytes"] - ap["operand_bytes"] == 32 * 512 * 128 * 2  # O is not rotated
    ad = {p["id"]: p for p in grid.points(PLAN, "attention_decode", "h100")}["ad/llama3_8b/bf16/B4/L8192"]
    assert ad["bytes"] - ad["operand_bytes"] == 4 * 32 * 128 * 2
    l2 = 50 * 2**20
    c = grid.copies_needed(ap["operand_bytes"], l2, 3.0, warm=False)
    assert c * ap["operand_bytes"] > 3 * l2


def test_compare_points_exist_and_fp8_ones_only_where_supported():
    for device, spec in PLAN["devices"].items():
        ids = {p["id"] for p in grid.all_points(PLAN, device)}
        for pid in PLAN["timing"]["compare_points"]:
            assert (pid in ids) == (spec["fp8"] or "/fp8/" not in pid), (device, pid)
