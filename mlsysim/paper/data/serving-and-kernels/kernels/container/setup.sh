#!/bin/sh
# Build part C's measurement environment on the pinned CUDA base image.
#
# The Runware Dockerfile runs this at build time and the RunPod launcher runs it
# on a fresh pod, so both providers measure with the same software:
#   - Python 3.12 from Ubuntu 24.04, in a venv at PREFIX/venv
#   - the packages of requirements.lock, installed with --require-hashes
#   - BabelStream at the commit in plan.json, built with the image's nvcc
#
# Usage: setup.sh KERNELS_DIR   (the folder with plan.json and container/)
set -eu

KERNELS_DIR="${1:?usage: setup.sh KERNELS_DIR}"
PREFIX="${MLSYSIM_C_PREFIX:-/opt/mlsysim-c}"
BABELSTREAM_REPO="https://github.com/UoB-HPC/BabelStream.git"
BABELSTREAM_COMMIT="f6ae48de899408cf50c24079417dc71a03dbb5a8"
# Compute capabilities to build SASS for, when this nvcc supports them: A100, L4, H100/H200, B200, B300.
WANTED_ARCHS="80 89 90 100 103"

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends python3.12 python3.12-venv git ca-certificates
mkdir -p "$PREFIX"
dpkg-query -W -f='${Package}=${Version}\n' python3.12 git > "$PREFIX/apt-versions.txt"

python3.12 -m venv "$PREFIX/venv"
# The same two indexes the lock was compiled with. torch==2.13.0+cu129 is only on PyTorch's
# index, and --require-hashes accepts only files whose hashes are in the lock.
"$PREFIX/venv/bin/python" -m pip install --no-cache-dir --no-deps --require-hashes \
    --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu129 \
    -r "$KERNELS_DIR/container/requirements.lock"
"$PREFIX/venv/bin/python" -m pip freeze --all > "$PREFIX/pip-freeze.txt"

# BabelStream: a git checkout is verified by its commit hash.
src="$PREFIX/babelstream-src"
rm -rf "$src"
git init -q "$src"
git -C "$src" fetch -q --depth 1 "$BABELSTREAM_REPO" "$BABELSTREAM_COMMIT"
git -C "$src" checkout -q FETCH_HEAD
test "$(git -C "$src" rev-parse HEAD)" = "$BABELSTREAM_COMMIT"

supported="$(nvcc --list-gpu-arch | sed -n 's/^compute_\([0-9]*\)$/\1/p' | tr '\n' ' ')"
gencode=""
last=""
for arch in $WANTED_ARCHS; do
    case " $supported " in
        *" $arch "*) gencode="$gencode -gencode arch=compute_$arch,code=sm_$arch"; last="$arch" ;;
        *) echo "nvcc has no compute_$arch, so BabelStream has no SASS for it" >&2 ;;
    esac
done
test -n "$last"
gencode="$gencode -gencode arch=compute_$last,code=compute_$last"
# shellcheck disable=SC2086  # gencode is a list of flags
nvcc -O3 -std=c++17 -DCUDA -DDEFAULT -forward-unknown-to-host-compiler $gencode \
    -I"$src/src" -I"$src/src/cuda" "$src/src/main.cpp" "$src/src/cuda/CUDAStream.cu" \
    -o "$PREFIX/babelstream"
{ nvcc --version; echo "gencode:$gencode"; echo "commit: $BABELSTREAM_COMMIT"; } > "$PREFIX/babelstream-build.txt"
echo "setup done: $PREFIX"
