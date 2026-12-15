"""Sample every GPU's power, clocks and clock event reasons at a fixed interval, in its own process.

    python sampler.py --out RUN_DIR/sampler.csv.gz --interval 0.1

Needs ``nvidia-ml-py``. One CSV row per tick: ``time.perf_counter()`` (the clock the
runner's phase times use), ``time.time()``, then for each GPU in NVML order its
power (mW), SM clock (MHz), memory clock (MHz) and clock event reasons (bit mask).
Rows go to a gzip file that is flushed every few seconds. SIGTERM or SIGINT ends
the loop and closes the file cleanly.
"""

from __future__ import annotations

import argparse
import gzip
import signal
import time

STOP = False


def _stop(signum, frame):
    global STOP
    STOP = True


def header(count: int) -> str:
    cols = ["perf_s", "unix_s"]
    for i in range(count):
        cols += [f"gpu{i}_power_mw", f"gpu{i}_sm_mhz", f"gpu{i}_mem_mhz", f"gpu{i}_reasons"]
    return ",".join(cols)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--interval", type=float, default=0.1)
    args = parser.parse_args(argv)
    import pynvml as n

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    n.nvmlInit()
    handles = [n.nvmlDeviceGetHandleByIndex(i) for i in range(n.nvmlDeviceGetCount())]
    reasons = getattr(n, "nvmlDeviceGetCurrentClocksEventReasons", None) or n.nvmlDeviceGetCurrentClocksThrottleReasons
    flushed = time.monotonic()
    with gzip.open(args.out, "wt") as out:
        out.write(header(len(handles)) + "\n")
        next_tick = time.perf_counter()
        while not STOP:
            row = [f"{time.perf_counter():.4f}", f"{time.time():.3f}"]
            for h in handles:
                try:
                    row += [str(n.nvmlDeviceGetPowerUsage(h)), str(n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)),
                            str(n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM)), str(int(reasons(h)))]
                except n.NVMLError:
                    row += ["", "", "", ""]
            out.write(",".join(row) + "\n")
            if time.monotonic() - flushed > 5:
                out.flush()
                flushed = time.monotonic()
            next_tick += args.interval
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()
    n.nvmlShutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
