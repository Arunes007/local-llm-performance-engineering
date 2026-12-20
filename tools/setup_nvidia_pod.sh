#!/usr/bin/env bash
# Build the pinned CUDA llama-server on an NVIDIA Linux host.
#
# Pins the same llama.cpp commit as the tested macOS reference build (historical
# Homebrew; reproducible via tools/setup_macos.sh):
#   version: 9000 (1a03cf47f)
# Tested on: Ubuntu 22.04 / 24.04, CUDA 12.x devel image, RTX 4090 (Ada, sm_89).
# Run from the repository root after staging the model (tools/fetch_model.py).
set -euo pipefail

LLAMA_CPP_REPO="${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp}"
LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e}"
# Persistent by default: lives on the instance's container disk (/workspace) so a
# stopped instance keeps the build. Override e.g. LLAMA_CPP_DIR=/opt/llama.cpp
# if you prefer to rebuild on the root filesystem.
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-/workspace/llama.cpp}"
LLAMA_CPP_BUILD="${LLAMA_CPP_BUILD:-$LLAMA_CPP_DIR/build}"
CUDA_ARCH="${CUDA_ARCH:-89}"   # Ada Lovelace (RTX 4090); override for other GPUs
JOBS="${JOBS:-$(nproc)}"

die() { echo "ERROR: $*" >&2; exit 1; }

command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found: run this on the NVIDIA GPU host"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"

if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi
command -v nvcc >/dev/null 2>&1 || die "nvcc not found: start the host from a CUDA devel image (e.g. nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04)"

missing=()
command -v git >/dev/null 2>&1 || missing+=(git)
command -v cmake >/dev/null 2>&1 || missing+=(cmake)
command -v make >/dev/null 2>&1 || missing+=(build-essential)
if [ "${#missing[@]}" -gt 0 ]; then
  [ "$(id -u)" -eq 0 ] || die "missing packages (${missing[*]}); install them as root first"
  apt-get update -qq
  apt-get install -y -qq "${missing[@]}"
fi

if [ ! -d "$LLAMA_CPP_DIR/.git" ]; then
  mkdir -p "$(dirname "$LLAMA_CPP_DIR")"
  git clone -q "$LLAMA_CPP_REPO" "$LLAMA_CPP_DIR"
fi
git -C "$LLAMA_CPP_DIR" fetch -q origin "$LLAMA_CPP_COMMIT" || git -C "$LLAMA_CPP_DIR" fetch -q --all --tags
git -C "$LLAMA_CPP_DIR" checkout -q --detach "$LLAMA_CPP_COMMIT"
actual_commit="$(git -C "$LLAMA_CPP_DIR" rev-parse HEAD)"
[ "$actual_commit" = "$LLAMA_CPP_COMMIT" ] || die "checkout mismatch: $actual_commit != $LLAMA_CPP_COMMIT"

cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_WEBUI=OFF
cmake --build "$LLAMA_CPP_BUILD" --target llama-server -j "$JOBS"

BIN="$LLAMA_CPP_BUILD/bin/llama-server"
[ -x "$BIN" ] || die "build did not produce $BIN"
echo "--- llama-server --version ---"
"$BIN" --version 2>&1 | tail -n 8
echo "--- binary ---"
sha256sum "$BIN"
echo "llama.cpp commit: $actual_commit"
echo "NVIDIA runtime ready: $BIN"
