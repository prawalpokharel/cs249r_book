#!/usr/bin/env python3
"""Time the AllReduce a tensor-parallel decode step issues, on its own, on GPUs 0..tp-1.

``measure_tp_decode.py`` runs this before the engines of each container:

    python paper/scripts/tp_collectives.py --tp 8 --hidden 8192 --vocab 128256 --batches 1,16,64 --out result.json
    python paper/scripts/tp_collectives.py --boards --out boards.json    # every visible GPU's HBM read rate

Each message is batch x hidden float16 values, the activation one decode step
reduces after each attention and feed-forward block. Two variants run, each in
fresh processes because vLLM fixes the choice when its process group starts:

* ``custom``: vLLM's ``tensor_model_parallel_all_reduce`` with its custom AllReduce
  allowed, captured in a CUDA graph through vLLM's ``graph_capture()``, which is how
  the decode step calls it. If vLLM decides the GPUs do not support the custom
  kernel, it falls back to NCCL and the result says so.
* ``pynccl``: the same call with the custom AllReduce switched off
  (``set_custom_all_reduce(False)``), which uses NCCL inside the graph.

The ``custom`` processes also time, with eager NCCL through ``torch.distributed``:
the same AllReduce as a plain reference; the logits gather each decode step does
outside the graph (batch x vocab / tp values per rank, gathered to rank 0); and a
large AllReduce (``--bus-bytes``) for the bus bandwidth the fabric reaches. Each
graph timing captures ``ops`` operations in one graph, replays it ``warm`` times,
then times ``timed`` replays with CUDA events. Every rank reports its own times.

``--boards`` instead times, on every visible GPU in turn, ``sum()`` over a
``--read-bytes`` float16 tensor, which reads it once from HBM.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
from pathlib import Path


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, args: dict, port: int, variant: str, result_dir: str) -> None:
    import torch
    import torch.distributed as dist
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel, ensure_model_parallel_initialized,
        get_tp_group, graph_capture, init_distributed_environment, set_custom_all_reduce)

    torch.cuda.set_device(rank)
    set_custom_all_reduce(variant == "custom")
    init_distributed_environment(world_size=args["tp"], rank=rank, local_rank=rank,
                                 distributed_init_method=f"tcp://127.0.0.1:{port}", backend="nccl")
    ensure_model_parallel_initialized(args["tp"], 1)
    group = get_tp_group()
    ca = group.ca_comm
    result = {"rank": rank, "variant": variant,
              "custom_allreduce": bool(ca is not None and not ca.disabled),
              "pynccl": bool(group.pynccl_comm is not None and not group.pynccl_comm.disabled),
              "messages": []}
    warm = torch.zeros(1, device="cuda")
    dist.all_reduce(warm, group=group.device_group)  # create the communicators before capture
    torch.cuda.synchronize()
    for batch in args["batches"]:
        n = batch * args["hidden"]
        entry = {"batch": batch, "elements": n, "bytes": 2 * n}
        if ca is not None and not ca.disabled:
            entry["custom_kernel_used"] = bool(ca.should_custom_ar(torch.empty(n, dtype=torch.float16, device="cuda")))
        else:
            entry["custom_kernel_used"] = False
        with graph_capture() as context:
            # Zeros, so repeated in-place reductions (the NCCL path) cannot overflow float16.
            x = torch.zeros(n, dtype=torch.float16, device="cuda")
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=context.stream):
                for _ in range(args["ops"]):
                    tensor_model_parallel_all_reduce(x)
        for _ in range(args["warm"]):
            graph.replay()
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args["timed"]):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        entry["graph_us_per_op"] = start.elapsed_time(end) * 1000.0 / (args["timed"] * args["ops"])
        del graph
        if variant == "custom":
            z = torch.zeros(n, dtype=torch.float16, device="cuda")
            for _ in range(args["warm"] * 10):
                dist.all_reduce(z, group=group.device_group)
            torch.cuda.synchronize()
            dist.barrier(group=group.cpu_group)
            start.record()
            for _ in range(args["timed"] * 10):
                dist.all_reduce(z, group=group.device_group)
            end.record()
            torch.cuda.synchronize()
            entry["torch_nccl_eager_us_per_op"] = start.elapsed_time(end) * 1000.0 / (args["timed"] * 10)
            # The logits gather: each rank holds batch x vocab / tp values, rank 0 receives all of them.
            shard = torch.zeros(batch * args["vocab"] // args["tp"], dtype=torch.float16, device="cuda")
            parts = [torch.empty_like(shard) for _ in range(args["tp"])] if rank == 0 else None
            for _ in range(args["warm"] * 10):
                dist.gather(shard, parts, dst=group.ranks[0], group=group.device_group)
            torch.cuda.synchronize()
            dist.barrier(group=group.cpu_group)
            start.record()
            for _ in range(args["timed"] * 10):
                dist.gather(shard, parts, dst=group.ranks[0], group=group.device_group)
            end.record()
            torch.cuda.synchronize()
            entry["gather_bytes_per_rank"] = 2 * shard.numel()
            entry["torch_nccl_gather_us_per_op"] = start.elapsed_time(end) * 1000.0 / (args["timed"] * 10)
        result["messages"].append(entry)
    if variant == "custom":
        big = torch.zeros(args["bus_bytes"] // 2, dtype=torch.float16, device="cuda")
        for _ in range(5):
            dist.all_reduce(big, group=group.device_group)
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            dist.all_reduce(big, group=group.device_group)
        end.record()
        torch.cuda.synchronize()
        seconds = start.elapsed_time(end) / 1000.0 / 20
        n = args["tp"]
        result["bus_bandwidth"] = {"bytes": args["bus_bytes"], "seconds_per_op": seconds,
                                   "bus_gb_per_s": 2 * (n - 1) / n * args["bus_bytes"] / seconds / 1e9}
    Path(result_dir, f"{variant}-{rank}.json").write_text(json.dumps(result))
    dist.barrier(group=group.cpu_group)
    destroy_model_parallel()
    destroy_distributed_environment()


def boards(read_bytes: int, repeats: int) -> dict:
    """HBM read bandwidth of every visible GPU: sum() over a float16 tensor of read_bytes."""
    import torch

    out = []
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            x = torch.ones(read_bytes // 2, dtype=torch.float16, device="cuda")
            for _ in range(3):
                x.sum()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                x.sum()
            end.record()
            torch.cuda.synchronize()
            seconds = start.elapsed_time(end) / 1000.0 / repeats
            out.append({"cuda_index": index, "uuid": "GPU-" + str(torch.cuda.get_device_properties(index).uuid),
                        "bytes": read_bytes, "seconds": seconds, "read_gb_per_s": read_bytes / seconds / 1e9})
            del x
            torch.cuda.empty_cache()
    return {"gpus": out}


def run(args: dict) -> dict:
    import torch.multiprocessing as mp

    out = {"tp": args["tp"], "hidden": args["hidden"], "vocab": args["vocab"], "dtype": "float16",
           "ops_per_graph": args["ops"],
           "warm_replays": args["warm"], "timed_replays": args["timed"], "variants": {}}
    for variant in ("custom", "pynccl"):
        errors = []
        # A port picked as free can be taken before the rendezvous binds it, so try three ports.
        for _ in range(3):
            with tempfile.TemporaryDirectory() as result_dir:
                try:
                    mp.spawn(_worker, args=(args, _free_port(), variant, result_dir), nprocs=args["tp"], join=True)
                    ranks = [json.loads(Path(result_dir, f"{variant}-{r}.json").read_text())
                             for r in range(args["tp"])]
                    out["variants"][variant] = {"ranks": ranks, "failed_attempts": errors}
                    break
                except Exception as exc:  # keep the other variant
                    errors.append(repr(exc)[-2000:])
        else:
            out["variants"][variant] = {"error": errors[-1], "failed_attempts": errors}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", action="store_true")
    parser.add_argument("--read-bytes", type=int, default=4 << 30)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--tp", type=int)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--vocab", type=int)
    parser.add_argument("--bus-bytes", type=int, default=256 << 20)
    parser.add_argument("--batches", default="1,16,64")
    parser.add_argument("--ops", type=int, default=100)
    parser.add_argument("--warm", type=int, default=3)
    parser.add_argument("--timed", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args(argv)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if a.boards:
        a.out.write_text(json.dumps(boards(a.read_bytes, a.repeats), indent=2) + "\n")
        return 0
    if not (a.tp and a.hidden and a.vocab):
        parser.error("--tp, --hidden, and --vocab are required without --boards")
    args = {"tp": a.tp, "hidden": a.hidden, "vocab": a.vocab, "bus_bytes": a.bus_bytes,
            "batches": [int(b) for b in a.batches.split(",")], "ops": a.ops, "warm": a.warm, "timed": a.timed}
    a.out.write_text(json.dumps(run(args), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
