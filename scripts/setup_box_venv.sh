#!/usr/bin/env bash
# Sets up the vLLM runtime environment (uv venv, Python 3.12) under $OCTAVE_BASE. Resumable:
# every step writes a marker to $BASE/logs/venv.steps and is skipped on the next run;
# the uv cache under $BASE/.uvcache keeps wheels that were already downloaded.
# No root, no Docker, nothing in ~ (Python, cache and venv live under $BASE). Needs `uv` on PATH
# (or $HOME/.local/bin/uv). Nothing runs on the GPU.
#
#   OCTAVE_BASE=$HOME/octave-cuda bash scripts/setup_box_venv.sh
#   # or detached and niced:
#   systemd-run --user --unit=octave-venv --collect -p Nice=10 -p IOSchedulingClass=idle \
#     env OCTAVE_BASE=$HOME/octave-cuda bash <repo>/scripts/setup_box_venv.sh
#
# Done = line "DONE" in $BASE/logs/setup_venv.log. The last step creates $BASE/cudahome, a minimal CUDA_HOME made
# of the nvcc wheel inside the venv (the extension build needs nvcc of torch's CUDA major; no system toolkit needed),
# and $BASE/octave.env (CUDA_HOME, PATH) to source before building or testing the kernels.
set -euo pipefail

BASE="${OCTAVE_BASE:-$HOME/octave-cuda-data}"
VENV="${OCTAVE_VENV:-$BASE/venv}"
# vLLM main including PR #71999 (lm_head fix for Qwen4 int4 checkpoints); the patch series is written against it
VLLM_SHA="${VLLM_SHA:-16d57e9e7d2d5457a5b29bacac00e422a5ed405c}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0rc1.dev324+g16d57e9e7}"
CUDA_VARIANT="${CUDA_VARIANT:-cu132}"       # the only variant wheels.vllm.ai builds for this commit
NVCC_SPEC="${NVCC_SPEC:-}"                  # empty = matching the nvidia-cuda-runtime in the venv
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
[ -x "$UV" ] || { echo "uv not found: install it (https://docs.astral.sh/uv/) or set UV=<path>" >&2; exit 1; }

export UV_CACHE_DIR="${UV_CACHE_DIR:-$BASE/.uvcache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$BASE/.uvpython}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_LINK_MODE=copy
export TMPDIR="$BASE/tmp"

mkdir -p "$BASE/logs" "$TMPDIR"
LOG="$BASE/logs/setup_venv.log"
STEPS="$BASE/logs/venv.steps"
touch "$STEPS"
echo "setup log: $LOG"
exec >>"$LOG" 2>&1
echo "$(date -Is) start vllm=$VLLM_SHA variant=$CUDA_VARIANT venv=$VENV"

done_step() { grep -qx "$1" "$STEPS"; }
mark() { echo "$1" >>"$STEPS"; echo "$(date -Is) ok $1"; }

if ! done_step python; then
  "$UV" python install 3.12
  mark python
fi

if ! done_step venv; then
  [ -x "$VENV/bin/python" ] || "$UV" venv -p 3.12 "$VENV"
  mark venv
fi

if ! done_step vllm; then
  "$UV" pip install --python "$VENV/bin/python" \
    "vllm[bench]==$VLLM_VERSION" \
    --extra-index-url "https://wheels.vllm.ai/$VLLM_SHA/$CUDA_VARIANT" \
    --torch-backend="$CUDA_VARIANT" \
    --index-strategy unsafe-best-match
  mark vllm
fi

if ! done_step nvcc; then
  # nvcc as a pip wheel (no system CUDA toolkit needed): same CUDA minor as torch's runtime.
  if [ -z "$NVCC_SPEC" ]; then
    rt=$("$UV" pip show --python "$VENV/bin/python" nvidia-cuda-runtime 2>/dev/null | awk '/^Version:/{print $2}')
    [ -n "$rt" ] || { echo "nvidia-cuda-runtime missing in the venv"; exit 1; }
    NVCC_SPEC="==$(echo "$rt" | cut -d. -f1-2).*"
  fi
  # pytest: the kernel tests (tests/) run with the same interpreter
  "$UV" pip install --python "$VENV/bin/python" \
    "nvidia-cuda-nvcc$NVCC_SPEC" "nvidia-cuda-cccl$NVCC_SPEC" ninja pytest
  mark nvcc
fi

# CUDA_HOME shim: the nvcc wheel has bin/, include/, nvvm/ but ships the runtime only as libcudart.so.<major>,
# while torch's extension builder links -lcudart from $CUDA_HOME/lib64.
nvcc=$(find "$VENV" -path '*/bin/nvcc' -type f | head -1)
[ -n "$nvcc" ] || { echo "nvcc missing in the venv"; exit 1; }
nv=$(dirname "$(dirname "$nvcc")")
cudart=$(find "$nv/lib" -maxdepth 1 -name 'libcudart.so.*' | sort | head -1)
[ -n "$cudart" ] || { echo "libcudart.so.* missing next to nvcc ($nv/lib)"; exit 1; }
SHIM="$BASE/cudahome"
mkdir -p "$SHIM/lib64"
for d in bin include nvvm; do ln -sfn "$nv/$d" "$SHIM/$d"; done
ln -sfn "$cudart" "$SHIM/lib64/libcudart.so"
cat >"$BASE/octave.env" <<EOF
# source this before building/testing the kernels (written by setup_box_venv.sh)
export OCTAVE_BASE="$BASE"
export CUDA_HOME="$SHIM"
export PATH="$SHIM/bin:$VENV/bin:\$PATH"
EOF

# Check without a GPU context: record versions and paths.
"$VENV/bin/python" - <<'PY'
import importlib.metadata as md, torch, vllm, sys
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("vllm", vllm.__version__)
for p in ("nvidia-cuda-runtime", "nvidia-cuda-nvcc", "flashinfer-python", "triton"):
    try:
        print(p, md.version(p))
    except md.PackageNotFoundError:
        print(p, "missing")
PY
"$SHIM/bin/nvcc" --version | tail -2
du -sh "$VENV" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" || true
echo "$(date -Is) DONE (next: source $BASE/octave.env)"
