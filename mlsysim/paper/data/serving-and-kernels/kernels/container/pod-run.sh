#!/bin/sh
# On a part C pod: build the environment with setup.sh, run the session, then write
# the exit code. launch_runpod.py uploads the kernels folder to the path the Dockerfile
# uses and starts this detached over SSH. The environment variables and the setup
# step match the Dockerfile's, so both providers measure with the same software.
#
# Usage: pod-run.sh DEVICE_KEY [suite.run session options, for example --smoke or --passes 1]
# MLSYSIM_C_SALT reaches this process through its environment only.
#
# Exit codes: 64 when setup.sh failed, otherwise the session's own code (0, 1 or 2).
# MLSYSIM_C_PREFIX, MLSYSIM_C_WORK, MLSYSIM_C_PROC1_ENVIRON and MLSYSIM_C_PYTHON_LINK exist for the tests.
set -u
PREFIX=${MLSYSIM_C_PREFIX:-/opt/mlsysim-c}
REMOTE="$PREFIX/kernels"
WORK=${MLSYSIM_C_WORK:-/root/mlsysim-c-work}
# sshd gives this shell the PATH from /etc/environment, not the image's, so nvcc is
# missing. Take PATH and LD_LIBRARY_PATH from the pod's main process, which has the
# image's environment, and put the CUDA toolkit first in any case.
ENVIRON=${MLSYSIM_C_PROC1_ENVIRON:-/proc/1/environ}
for var in PATH LD_LIBRARY_PATH; do
    val=$(tr '\000' '\n' < "$ENVIRON" 2>/dev/null | sed -n "s/^$var=//p" | head -n 1)
    if [ -n "$val" ]; then
        export "$var=$val"
    fi
done
export PATH="/usr/local/cuda/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLSYSIM_C_PREFIX="$PREFIX" \
    MLSYSIM_C_BABELSTREAM="$PREFIX/babelstream"
DEVICE="$1"
shift
mkdir -p "$WORK"
echo $$ > "$WORK/run.pid"
code=0
echo "setup started $(date -u +%FT%TZ) with PATH=$PATH"
sh "$REMOTE/container/setup.sh" "$REMOTE" || code=64
if [ "$code" -eq 0 ]; then  # python on PATH, as the Dockerfile links it
    ln -sf /usr/bin/python3.12 "${MLSYSIM_C_PYTHON_LINK:-/usr/local/bin/python}" || echo "python was not linked"
fi
echo "setup finished $(date -u +%FT%TZ) with code $code"
cd "$REMOTE" || code=64
if [ "$code" -eq 0 ]; then
    "$PREFIX/venv/bin/python" -m suite.run session \
        --device-key "$DEVICE" --out "$WORK/results" "$@"
    code=$?
fi
echo "session finished $(date -u +%FT%TZ) with code $code"
cp "$PREFIX"/*.txt "$WORK/" 2>/dev/null
echo "$code" > "$WORK/exit_code.tmp" && mv "$WORK/exit_code.tmp" "$WORK/exit_code"
exit "$code"
