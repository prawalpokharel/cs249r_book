"""The probe's control file: knobs the runner sets, counters each engine process keeps.

Standard library only. The runner creates the file in /dev/shm before every engine
start and passes its path in ``TP_DECODE_PROBE_FILE``. Every process that loads the
plugin maps the same file with ``mmap``. ``multiprocessing.shared_memory`` is not
used, because its resource tracker removes the segment when a process exits.

Layout, all little-endian 64-bit integers after the 8-byte magic:

* knobs at ``KNOBS``: spans on, driver delay (ns), worker delay (ns), GPU sleep
  (cycles), generation, profile start step, profile steps, reserved;
* one slot per role at ``SLOTS``: slot 0 is the engine step (scheduler), slot 1 + r
  is TP rank r. Each slot has the fields in ``FIELDS``. Only one process writes a
  slot, so plain aligned stores are enough;
* a registry at ``REGISTRY`` with one (pid, status) row per plugin load, appended
  under ``flock``.
"""

from __future__ import annotations

import fcntl
import mmap
import os
import struct

MAGIC = b"TPDPRB01"
SIZE = 8192
KNOBS = 64
KNOB_NAMES = ("spans_on", "driver_delay_ns", "worker_delay_ns", "gpu_sleep_cycles", "generation",
              "profile_start", "profile_steps", "reserved")
SLOTS = 256
SLOT_COUNT = 17
SLOT_SIZE = 128
FIELDS = ("pid", "role", "rank", "steps", "replays", "delays", "sleeps", "spans", "errors", "patched",
          "version", "multi_replay", "overflow", "profiled", "last_error", "reserved")
REGISTRY = SLOTS + SLOT_COUNT * SLOT_SIZE
REGISTRY_ROWS = 64
SCHEDULER, WORKER = 1, 2
# Registry statuses.
INSTALLED, NO_FILE, UNKNOWN_VERSION, FAILED = 1, 2, 3, 4
# Version tags.
V064, V035 = 64, 35

assert REGISTRY + 8 + REGISTRY_ROWS * 16 <= SIZE


def worker_slot(rank: int) -> int:
    return 1 + rank


class Control:
    """A mapped control file. ``create`` resets it, the constructor attaches to it."""

    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        self._fd = os.open(self.path, os.O_RDWR)
        self.mm = mmap.mmap(self._fd, SIZE)
        if self.mm[:8] != MAGIC:
            raise ValueError(f"{self.path} is not a probe control file")

    @classmethod
    def create(cls, path: str | os.PathLike) -> "Control":
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.ftruncate(fd, SIZE)
            os.pwrite(fd, MAGIC + bytes(SIZE - len(MAGIC)), 0)
        finally:
            os.close(fd)
        return cls(path)

    def close(self) -> None:
        self.mm.close()
        os.close(self._fd)

    # knobs ------------------------------------------------------------------

    def knobs(self) -> tuple[int, ...]:
        return struct.unpack_from("<8q", self.mm, KNOBS)

    def knob_dict(self) -> dict:
        return dict(zip(KNOB_NAMES, self.knobs()))

    def set_knobs(self, **values: int) -> None:
        for name, value in values.items():
            struct.pack_into("<q", self.mm, KNOBS + 8 * KNOB_NAMES.index(name), int(value))

    # slots ------------------------------------------------------------------

    def _offset(self, slot: int, field: str) -> int:
        if not 0 <= slot < SLOT_COUNT:
            raise IndexError(f"slot {slot} is out of range")
        return SLOTS + slot * SLOT_SIZE + 8 * FIELDS.index(field)

    def get(self, slot: int, field: str) -> int:
        return struct.unpack_from("<q", self.mm, self._offset(slot, field))[0]

    def put(self, slot: int, field: str, value: int) -> None:
        struct.pack_into("<q", self.mm, self._offset(slot, field), int(value))

    def add(self, slot: int, field: str, amount: int = 1) -> None:
        offset = self._offset(slot, field)
        struct.pack_into("<q", self.mm, offset, struct.unpack_from("<q", self.mm, offset)[0] + amount)

    def slot(self, slot: int) -> dict:
        return dict(zip(FIELDS, struct.unpack_from(f"<{len(FIELDS)}q", self.mm, SLOTS + slot * SLOT_SIZE)))

    def slots(self) -> dict[int, dict]:
        """Every slot a process has claimed, by slot number."""
        return {i: s for i in range(SLOT_COUNT) if (s := self.slot(i))["pid"]}

    def zero_counters(self) -> None:
        """Clear the per-slot counters, keeping each slot's identity (pid, role, rank, patched, version)."""
        keep = {"pid", "role", "rank", "patched", "version"}
        for i in range(SLOT_COUNT):
            for field in FIELDS:
                if field not in keep:
                    self.put(i, field, 0)

    # registry ---------------------------------------------------------------

    def register(self, pid: int, status: int) -> None:
        fcntl.flock(self._fd, fcntl.LOCK_EX)
        try:
            count = struct.unpack_from("<q", self.mm, REGISTRY)[0]
            if count < REGISTRY_ROWS:
                struct.pack_into("<qq", self.mm, REGISTRY + 8 + 16 * count, pid, status)
            struct.pack_into("<q", self.mm, REGISTRY, count + 1)
        finally:
            fcntl.flock(self._fd, fcntl.LOCK_UN)

    def registry(self) -> list[tuple[int, int]]:
        count = min(struct.unpack_from("<q", self.mm, REGISTRY)[0], REGISTRY_ROWS)
        return [struct.unpack_from("<qq", self.mm, REGISTRY + 8 + 16 * i) for i in range(count)]


def heartbeat_problems(slots: dict[int, dict], registry: list[tuple[int, int]], version: int, tp: int) -> list[str]:
    """What is missing after a generation: the engine step and every TP rank must have run patched code."""
    problems = []
    if not registry:
        problems.append("no process loaded the probe plugin")
    if any(status != INSTALLED for _, status in registry):
        problems.append(f"plugin load statuses {sorted({s for _, s in registry})}, expected only {INSTALLED}")
    expected = [0] + [worker_slot(r) for r in range(tp)]
    for slot in expected:
        s = slots.get(slot)
        name = "engine step" if slot == 0 else f"rank {slot - 1}"
        if s is None:
            problems.append(f"{name}: no process claimed its slot")
            continue
        if s["version"] != version:
            problems.append(f"{name}: version tag {s['version']}, expected {version}")
        if s["steps"] <= 0:
            problems.append(f"{name}: no steps counted")
        if s["errors"]:
            problems.append(f"{name}: {s['errors']} probe errors (last code {s['last_error']})")
    extra = sorted(set(slots) - set(expected))
    if extra:
        problems.append(f"unexpected slots {extra}")
    if version == V064 and 0 in slots and 1 in slots and slots[0]["pid"] != slots[1]["pid"]:
        problems.append("vLLM 0.6.4: the engine step and rank 0 should share one process")
    return problems
