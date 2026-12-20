#!/usr/bin/env bash
# Build the pinned Metal llama-server on macOS.
#
# Pins the same llama.cpp commit as the M1 Max reference bundle's Homebrew build:
#   version: 9000 (1a03cf47f)
# The historical bundle used Homebrew llama.cpp 1.2.0 at this commit; a source
# build may produce a different binary SHA-256, which environment.json records.
# Tested on: macOS 27.2.1 (Apple M1 Max, Metal); requires Xcode command-line
# tools (clang), git, and cmake.
# Run from the repository root after staging the model (tools/fetch_model.py).
set -euo pipefail

LLAMA_CPP_REPO="${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp}"
LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/.local/src/llama.cpp}"
LLAMA_CPP_BUILD="${LLAMA_CPP_BUILD:-$LLAMA_CPP_DIR/build}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

die() { echo "ERROR: $*" >&2; exit 1; }

[ "$(uname -s)" = "Darwin" ] || die "this script builds the macOS Metal runtime; run it on macOS"
command -v git >/dev/null 2>&1 || die "git not found: install the Xcode command-line tools (xcode-select --install)"
command -v cmake >/dev/null 2>&1 || die "cmake not found: install cmake (for example: brew install cmake)"
command -v clang++ >/dev/null 2>&1 || die "clang++ not found: install the Xcode command-line tools (xcode-select --install)"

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
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_WEBUI=OFF
cmake --build "$LLAMA_CPP_BUILD" --target llama-server -j "$JOBS"

BIN="$LLAMA_CPP_BUILD/bin/llama-server"
[ -x "$BIN" ] || die "build did not produce $BIN"
echo "--- llama-server --version ---"
"$BIN" --version 2>&1 | tail -n 8
echo "--- binary ---"
shasum -a 256 "$BIN"
echo "llama.cpp commit: $actual_commit"
echo "macOS runtime ready: $BIN"
