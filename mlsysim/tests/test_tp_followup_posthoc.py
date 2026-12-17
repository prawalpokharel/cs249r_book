"""Tests for the two analyses added after the follow-up's results: typical_steps.py and layer_cost.py."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLLOW = ROOT / "paper" / "scripts" / "tp_followup"
DATA = ROOT / "paper" / "data" / "gpu-tp-followup"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"tp_followup_{name}", FOLLOW / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


typical = _load("typical_steps")
layer = _load("layer_cost")


def generation(steps: list[float], forward: float, slower: float = 0.5) -> list[dict]:
    """Two ranks, a prefill step first. Each step is (entry, launch, forward end, step end, is_decode)."""
    starts = [0.0]
    for length in steps:
        starts.append(starts[-1] + length)
    out = []
    for rank, extra in ((0, slower), (1, 0.0)):
        out.append({"rank": rank, "steps": [[-9.0, -8.0, -7.0, -6.0, 0]] + [
            [s - 0.1, s, s + forward + extra, s + forward + extra + 0.1, 1] for s in starts]})
    return out


def test_steps_use_rank_0_and_the_shortest_forward():
    times, forwards = typical.steps_of([generation([3.0, 3.5], 2.0), {"ranks": generation([4.0], 2.2)}])
    assert times == pytest.approx([3.0, 3.5, 4.0])
    assert forwards == pytest.approx([2.0, 2.0, 2.2])


def test_steps_next_to_a_prefill_are_left_out():
    ranks = generation([3.0, 3.0, 3.0], 2.0)
    for rank in ranks:
        rank["steps"][2][4] = 0
    assert typical.steps_of([ranks])[0] == pytest.approx([3.0])


def _cell(tp: int, kind: str, block: str) -> dict:
    return {"go": 0.2, "config": {"version": "v064", "workload": "llama31_8b", "batch": 1, "output_tokens": 512,
                                  "block": block, "tp": tp, "knob": {"kind": kind}}}


def test_a_known_delay_comes_back_from_typical_steps_with_long_steps_present(tmp_path):
    """H is 1.0 ms. One step in five is 2 ms longer, and the delay run has fewer of those."""
    cells = {"tp2": _cell(2, "none", "host"), "tp4": _cell(4, "none", "host"), "tp8": _cell(8, "none", "host"),
             "tp8-delay": _cell(8, "driver_delay", "controls")}
    forward = {"tp2": 4.0, "tp4": 3.0, "tp8": 2.5, "tp8-delay": 2.5}
    archive = tmp_path / "traces.tar"
    with tarfile.open(archive, "w") as tar:
        for cid, gm in forward.items():
            step = gm + 0.2 + (2.0 if cid == "tp8-delay" else 1.0)
            every = 10 if cid == "tp8-delay" else 5
            steps = [step + (2.0 if i % every == 0 else 0.0) for i in range(50)]
            data = gzip.compress(json.dumps([generation(steps, gm)]).encode())
            info = tarfile.TarInfo(f"run/spans/{cid}.json.gz")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    floors = {"tp2": {"p0_floor_ms": "2.4"}, "tp4": {"p0_floor_ms": "1.2"}, "tp8": {"p0_floor_ms": "0.6"}}
    rows = {r["config"]: r for r in typical.run_rows({"pod_type": "H100-B", "run": 1}, cells, archive, floors)}
    assert rows["tp8"]["h_typical_ms"] == pytest.approx(1.0)
    assert rows["tp8"]["long_steps_share"] == pytest.approx(0.2)
    assert rows["tp8"]["long_steps_ms"] == pytest.approx(0.4)
    assert rows["tp8-delay"]["h_change_ms"] == pytest.approx(1.0)
    assert rows["tp8-delay"]["step_mean_ms"] - rows["tp8"]["step_mean_ms"] == pytest.approx(0.8)
    assert 0 < rows["host share"]["host_share"] < 1


def test_missing_archives_change_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(typical, "build", lambda root: ("", ["a100-run"]))
    assert typical.main(["--data", str(tmp_path)]) == 2
    assert not (tmp_path / typical.OUTPUT).exists()
    assert "a100-run" in capsys.readouterr().err


def test_the_layer_time_comes_from_8b_on_h100a_alone():
    per_layer = layer.layer_ms(DATA)
    rows = [r for r in csv.DictReader((DATA / "host_share.csv").open()) if r["pod_type"] == "H100-A"
            and r["cell"] == "f1" and r["run"] != "all"]
    assert per_layer["v064"] == pytest.approx(sum(float(r["a_ms"]) for r in rows) / len(rows) / 32)
    assert 0 < per_layer["v035"] < per_layer["v064"]


def test_the_layer_time_is_what_layer_overhead_ms_adds():
    """P1 plus the layer time is ServingModel's step with layer_overhead_ms set to it."""
    import mlsysim
    from mlsysim.solvers import ServingModel

    per_layer = layer.layer_ms(DATA)["v064"]
    model, gpu = mlsysim.Models.Language.Llama3_8B, mlsysim.Hardware.Cloud.H100

    def step(overhead: float) -> float:
        result = ServingModel().solve(model, gpu, seq_len=384, precision="fp16", layer_overhead_ms=overhead)
        return result.itl.to("ms").magnitude

    assert step(per_layer) - step(0.0) == pytest.approx(per_layer * model.layers)


def test_the_committed_layer_cost_file_is_current():
    assert layer.main(["--check"]) == 0


def test_no_group_mixes_the_fit_with_a_test():
    for row in layer.build(DATA, DATA.parent / "gpu-tp-decode"):
        used = (row["version"], row["workload"], row["batch"], row["source"]) == ("v035", "llama31_8b", "1", "follow-up")
        assert (row["group"] == "fit") == (used and row["tp"] != "1")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
