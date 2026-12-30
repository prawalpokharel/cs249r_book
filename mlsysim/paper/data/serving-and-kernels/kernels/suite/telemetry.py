"""NVML readings: a static snapshot, and a 10 Hz sampler in its own process.

Nothing here imports torch. The sampler runs in a spawned process, so it never
shares a CUDA context with the measuring process and costs the timed kernels
nothing but one NVML call per field every 100 ms.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import struct
import time

# time, SM clock MHz, memory clock MHz, temperature C, power W, clock event reasons, GPU utilisation %
SAMPLE_FIELDS = ("t", "sm_mhz", "mem_mhz", "temp_c", "power_w", "reasons", "util_pct")
_ROW = struct.Struct("<7d")


def _nvml():
    import pynvml  # nvidia-ml-py

    pynvml.nvmlInit()
    return pynvml


def _handle(nvml, uuid: str):
    return nvml.nvmlDeviceGetHandleByUUID(uuid)


def _safe(call, *args):
    try:
        value = call(*args)
    except Exception as error:  # an unsupported field must not stop the run
        return f"unavailable: {type(error).__name__}"
    if isinstance(value, bytes):
        return value.decode()
    return value


def snapshot(uuid: str) -> dict:
    """Driver, clocks, limits and modes of one GPU, read through NVML."""
    try:
        nvml = _nvml()
    except Exception as error:
        return {"nvml_ok": False, "nvml_error": f"{type(error).__name__}: {error}"}
    try:
        h = _handle(nvml, uuid)
        clock = nvml.NVML_CLOCK_SM, nvml.NVML_CLOCK_MEM
        ecc = _safe(nvml.nvmlDeviceGetEccMode, h)
        mig = _safe(nvml.nvmlDeviceGetMigMode, h)
        info = {
            "nvml_ok": True,
            "driver": _safe(nvml.nvmlSystemGetDriverVersion),
            "cuda_driver": _safe(nvml.nvmlSystemGetCudaDriverVersion_v2),
            "name": _safe(nvml.nvmlDeviceGetName, h),
            "memory_total_bytes": _safe(lambda: nvml.nvmlDeviceGetMemoryInfo(h).total),
            "ecc_mode": list(ecc) if isinstance(ecc, (list, tuple)) else ecc,
            "mig_mode": list(mig) if isinstance(mig, (list, tuple)) else mig,
            "power_limit_mw": _safe(nvml.nvmlDeviceGetPowerManagementLimit, h),
            "power_default_limit_mw": _safe(nvml.nvmlDeviceGetPowerManagementDefaultLimit, h),
            "enforced_power_limit_mw": _safe(nvml.nvmlDeviceGetEnforcedPowerLimit, h),
            "sm_clock_mhz": _safe(nvml.nvmlDeviceGetClockInfo, h, clock[0]),
            "mem_clock_mhz": _safe(nvml.nvmlDeviceGetClockInfo, h, clock[1]),
            "sm_max_mhz": _safe(nvml.nvmlDeviceGetMaxClockInfo, h, clock[0]),
            "mem_max_mhz": _safe(nvml.nvmlDeviceGetMaxClockInfo, h, clock[1]),
            "sm_default_app_mhz": _safe(nvml.nvmlDeviceGetDefaultApplicationsClock, h, clock[0]),
            "mem_default_app_mhz": _safe(nvml.nvmlDeviceGetDefaultApplicationsClock, h, clock[1]),
            "temperature_c": _safe(nvml.nvmlDeviceGetTemperature, h, nvml.NVML_TEMPERATURE_GPU),
            "persistence_mode": _safe(nvml.nvmlDeviceGetPersistenceMode, h),
            "compute_mode": _safe(nvml.nvmlDeviceGetComputeMode, h),
            "pcie_gen_max": _safe(nvml.nvmlDeviceGetMaxPcieLinkGeneration, h),
            "vbios": _safe(nvml.nvmlDeviceGetVbiosVersion, h),
        }
    except Exception as error:
        info = {"nvml_ok": False, "nvml_error": f"{type(error).__name__}: {error}"}
    finally:
        _safe(nvml.nvmlShutdown)
    return info


def _sample_loop(uuid: str, path: str, hz: float, stop) -> None:
    nvml = _nvml()
    h = _handle(nvml, uuid)
    period = 1.0 / hz
    reasons_call = (getattr(nvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
                    or nvml.nvmlDeviceGetCurrentClocksThrottleReasons)
    with open(path, "wb", buffering=0) as out:
        next_t = time.monotonic()
        while not stop.is_set():
            row = [time.monotonic()]
            for call, args in ((nvml.nvmlDeviceGetClockInfo, (h, nvml.NVML_CLOCK_SM)),
                               (nvml.nvmlDeviceGetClockInfo, (h, nvml.NVML_CLOCK_MEM)),
                               (nvml.nvmlDeviceGetTemperature, (h, nvml.NVML_TEMPERATURE_GPU)),
                               (nvml.nvmlDeviceGetPowerUsage, (h,)),
                               (reasons_call, (h,)),
                               (lambda handle: nvml.nvmlDeviceGetUtilizationRates(handle).gpu, (h,))):
                try:
                    row.append(float(call(*args)))
                except Exception:
                    row.append(float("nan"))
            row[4] /= 1000.0  # mW to W
            out.write(_ROW.pack(*row))
            next_t += period
            stop.wait(max(0.0, next_t - time.monotonic()))
    nvml.nvmlShutdown()


class Sampler:
    """Start a 10 Hz NVML sampler in a spawned process. stop() returns the rows."""

    def __init__(self, uuid: str, path: str, hz: float = 10.0):
        self.path = path
        self.error = None
        ctx = mp.get_context("spawn")
        self._stop = ctx.Event()
        self._proc = ctx.Process(target=_sample_loop, args=(uuid, path, hz, self._stop), daemon=True)

    def start(self) -> Sampler:
        try:
            self._proc.start()
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
        return self

    def stop(self) -> list[tuple]:
        if self._proc.pid is not None:
            self._stop.set()
            self._proc.join(timeout=10)
            if self._proc.is_alive():
                self._proc.kill()
                self.error = self.error or "sampler did not stop"
            elif self._proc.exitcode not in (0, None):
                self.error = self.error or f"sampler exit code {self._proc.exitcode}"
        rows = []
        if os.path.exists(self.path):
            with open(self.path, "rb") as handle:
                data = handle.read()
            usable = len(data) - len(data) % _ROW.size
            rows = [_ROW.unpack_from(data, i) for i in range(0, usable, _ROW.size)]
            os.remove(self.path)
        return rows
