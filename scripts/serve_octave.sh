#!/usr/bin/env bash
# Starts Qwen4 (AutoRound checkpoint) with Octave KV through the CUDA_OCTAVE backend (P4) in the foreground.
# Builds on scripts/serve_baseline.sh (same flags as the model card) and adds:
#   - the patch series 0002.. applied to the venv (idempotent, P6),
#   - the kernel library of this repo: $OCTAVE_CUDA_BUILD_DIR/_octave_cuda_C.so (default $OCTAVE_BASE/build/ext),
#     built here first if it is missing (CUDA_HOME default: $OCTAVE_BASE/cudahome from setup_box_venv.sh),
#   - vLLM issue #71952 on sm_86 (indexer_kv_dtype bf16, mamba-ssm-cache-dtype bfloat16) comes from serve_baseline.sh.
#
#   serve_octave.sh --kv octave_k3v3_compact|octave_k3v3|octave_k3v4|fp8 [--spec none|mtp] [--max-len 32768]
#                   [--port 8011] [--print]
#                   [-- more vllm arguments, e.g. --load-format dummy]
#
# --kv fp8 starts the same setup with fp8 KV (pool size comparison). Needs the GPU to itself (one vLLM per GPU).
# The server listens on 127.0.0.1:$PORT (OpenAI API, model name qwen4-35b-a3b); ready when /health answers 200.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/config/local.env" ] && . "$ROOT/config/local.env"
BASE="${OCTAVE_BASE:-$HOME/octave-cuda-data}"
KV=octave_k3v3_compact SPEC=none MAXLEN=32768 PORT="${OCTAVE_PORT:-8011}" PRINT=()
while [ $# -gt 0 ]; do
  case "$1" in
    --kv) KV="$2"; shift 2 ;;
    --spec) SPEC="$2"; shift 2 ;;
    --max-len) MAXLEN="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --print) PRINT=(--print); shift ;;
    --) shift; break ;;
    *) echo "unknown: $1" >&2; exit 2 ;;
  esac
done
case "$KV" in
  octave_k3v3_compact|octave_k3v3|octave_k3v4)
    # OCTAVE_VLLM_OVERLAY=<dir>: patched private copy of the vllm package (PYTHONPATH) instead of the shared venv
    [ -n "${OCTAVE_VLLM_OVERLAY:-}" ] && export PYTHONPATH="$OCTAVE_VLLM_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
    if [ ${#PRINT[@]} = 0 ]; then
      bash "$ROOT/scripts/apply_cuda_octave_patches.sh"
      export OCTAVE_CUDA_BUILD_DIR="${OCTAVE_CUDA_BUILD_DIR:-$BASE/build/ext}"
      lib="$OCTAVE_CUDA_BUILD_DIR/_octave_cuda_C.so"
      if [ ! -f "$lib" ]; then
        # JIT build once (1-3 min, CPU only); CUDA_HOME = nvcc of torch's CUDA major (setup_box_venv.sh shim)
        [ -z "${CUDA_HOME:-}" ] && [ -x "$BASE/cudahome/bin/nvcc" ] && export CUDA_HOME="$BASE/cudahome"
        : "${CUDA_HOME:?CUDA_HOME not set and no $BASE/cudahome (run scripts/setup_box_venv.sh)}"
        echo "building the Octave kernels -> $lib" >&2
        # venv/bin on PATH: torch's extension builder looks for ninja there (installed by setup_box_venv.sh)
        venv="${OCTAVE_VENV:-$BASE/venv}"
        PATH="$CUDA_HOME/bin:$venv/bin:$PATH" PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
          "$venv/bin/python" -c 'import octave_cuda.build as b; b.load()'
      fi
      export VLLM_CUDA_OCTAVE_LIB="$lib"
    fi
    ;;
  fp8) ;;
  *) echo "unknown KV: $KV" >&2; exit 2 ;;
esac
exec bash "$ROOT/scripts/serve_baseline.sh" --kv auto --spec "$SPEC" --max-len "$MAXLEN" --port "$PORT" "${PRINT[@]}" -- \
  --kv-cache-dtype "$KV" "$@"
