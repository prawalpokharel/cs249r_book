#!/usr/bin/env python3
"""Download the public InferenceX responses this study uses and record their hashes.

Each response is saved byte for byte under SNAPSHOT_DIR/<name>.json, and
SNAPSHOT_DIR/manifest.json lists the URL, UTC time, size and SHA-256 of every
file. Nothing is parsed here, so the saved bytes are exactly what the API
returned.

Usage: python3 fetch.py SNAPSHOT_DIR
"""

import datetime
import hashlib
import json
import pathlib
import sys
import urllib.parse
import urllib.request

BASE = "https://inferencex.semianalysis.com/api/v1"
MODEL = "Llama-3.3-70B-Instruct-FP8"
SEQUENCES = [(1024, 1024), (1024, 8192), (8192, 1024)]
UBENCH_GPUS = ["H100 SXM", "H200 SXM", "B200 SXM", "MI300X", "MI325X"]
PROVENANCE_DATE = "2025-10-29"


def requests():
    """Return (name, url) pairs in a fixed order."""
    out = [("benchmarks", f"{BASE}/benchmarks?model={urllib.parse.quote(MODEL)}")]
    for isl, osl in SEQUENCES:
        query = urllib.parse.urlencode({"model": MODEL, "isl": isl, "osl": osl})
        out.append((f"history_{isl}_{osl}", f"{BASE}/benchmarks/history?{query}"))
    for gpu in UBENCH_GPUS:
        query = urllib.parse.urlencode({"test": "mem-bw", "gpu": gpu})
        out.append((f"ubenchx_membw_{gpu.replace(' ', '_')}", f"{BASE}/views/ubenchx?{query}"))
    out.append(("workflow_info", f"{BASE}/workflow-info?date={PROVENANCE_DATE}"))
    out.append(("gpu_specs", f"{BASE}/views/gpu-specs"))
    return out


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "mlsysim-validation-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status != 200:
            raise RuntimeError(f"{url} answered {resp.status}")
        return resp.read()


def main(argv):
    if len(argv) != 2:
        sys.exit("usage: fetch.py SNAPSHOT_DIR")
    out_dir = pathlib.Path(argv[1])
    out_dir.mkdir(parents=True, exist_ok=False)
    entries = []
    for name, url in requests():
        body = fetch(url)
        json.loads(body)  # refuse a response that is not JSON
        path = out_dir / f"{name}.json"
        path.write_bytes(body)
        entries.append({
            "name": name,
            "url": url,
            "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        })
        print(f"{name}: {len(body)} bytes")
    (out_dir / "manifest.json").write_text(json.dumps({"files": entries}, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv)
