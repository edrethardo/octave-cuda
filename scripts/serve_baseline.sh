#!/usr/bin/env bash
# Starts vLLM (pinned commit, uv venv from setup_box_venv.sh) with the baseline checkpoint in the foreground.
# Flags follow the model card of MKRWW/Qwen4-35B-A3B-int4-AutoRound (section "One RTX 3090").
#
#   serve_baseline.sh --kv auto|bf16|fp8|turboquant_k3v4_nc|turboquant_3bit_nc \
#                     --spec none|mtp|dflash2 --max-len 32768 [--port 8011] [--print] [-- extra vllm args]
#
# --print only prints the command (no start). The start needs the GPU to itself (one vLLM per GPU;
# benchmarks/e2e/run_matrix.sh does this for the matrix). Paths from the environment (OCTAVE_BASE, OCTAVE_VENV,
# OCTAVE_MODEL, OCTAVE_DRAFTER) or config/local.env.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/config/local.env" ] && . "$ROOT/config/local.env"
BASE="${OCTAVE_BASE:-$HOME/octave-cuda-data}"
VENV="${OCTAVE_VENV:-$BASE/venv}"
# P6e: OCTAVE_VLLM_OVERLAY=<dir> (patched private copy of the vllm package) also for the fp8/baseline arms;
# serve_octave.sh sets it for the Octave arms (a second entry is harmless).
[ -n "${OCTAVE_VLLM_OVERLAY:-}" ] && export PYTHONPATH="$OCTAVE_VLLM_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
MODEL="${OCTAVE_MODEL:-$BASE/models/Qwen4-35B-A3B-int4-AutoRound}"
DRAFTER="${OCTAVE_DRAFTER:-$BASE/models/Qwen4-35B-A3B-Dflash2}"
KV=auto SPEC=none MAXLEN=32768 PORT="${OCTAVE_PORT:-8011}" PRINT=0
MTP_K="${MTP_K:-3}"          # model card: 3 draft tokens
DFLASH_K="${DFLASH_K:-7}"    # verify width 8 = anchor + 7 (drafter card; recipe K=7)
# P8 (concurrency): MAX_NUM_SEQS (2), CG_MAX (max_cudagraph_capture_size, 16), PREFIX_CACHE=0 -> --no-enable-prefix-caching
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}" CG_MAX="${CG_MAX:-16}"
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --kv) KV="$2"; shift 2 ;;
    --spec) SPEC="$2"; shift 2 ;;
    --max-len) MAXLEN="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --print) PRINT=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown: $1" >&2; exit 2 ;;
  esac
done

# caches under $BASE, not in ~
export HF_HOME="$BASE/cache/hf" VLLM_CACHE_ROOT="$BASE/cache/vllm" TRITON_CACHE_DIR="$BASE/cache/triton"
export FLASHINFER_WORKSPACE_BASE="$BASE/cache/flashinfer" TORCHINDUCTOR_CACHE_DIR="$BASE/cache/inductor"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

ARGS=(serve "$MODEL"
  --served-model-name qwen4-35b-a3b
  --host 127.0.0.1 --port "$PORT"
  --trust-remote-code
  --language-model-only
  --max-model-len "$MAXLEN"
  --gpu-memory-utilization "${GPU_UTIL:-0.97}"
  --max-num-seqs "$MAX_NUM_SEQS"
  --compilation-config "{\"max_cudagraph_capture_size\": $CG_MAX}"
  --engram-config '{"disk_offload": true}'
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4
  --seed 0
  # vLLM issue #71952 (sm_86): indexer KV in fp8 crashes in Triton (fp8e4nv) -> always bf16; SSM state bf16.
  # --enable-mamba-shared-prefix-checkpoint and compilation_config.mode=3 are deliberately NOT set
  # (silent accuracy regression according to the issue).
  --attention-config.indexer_kv_dtype bf16
  --mamba-ssm-cache-dtype bfloat16)

case "$KV" in
  auto) ;;
  bf16|bfloat16) ARGS+=(--kv-cache-dtype bfloat16) ;;
  fp8|turboquant_k3v4_nc|turboquant_3bit_nc) ARGS+=(--kv-cache-dtype "$KV") ;;
  *) echo "unknown KV: $KV" >&2; exit 2 ;;
esac
# turboquant_*: at the pinned commit not in the supported_kv_cache_dtypes of the NVIDIA QSA owner
# (vllm/models/qwen4_exp/nvidia); the start is still attempted and a start error documents "not supported".

case "$SPEC" in
  none) ;;
  mtp) ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_K,\"index_share_for_mtp_iteration\":false}") ;;
  dflash2)
    # vLLM picks the DFlash speculator partly by the path name ("dflash", recipe tonyd2wild): own link.
    # OCTAVE_DRAFTER_LINK (P6, 4-bit drafter): own link per drafter, the default link points at the BF16 one.
    link="${OCTAVE_DRAFTER_LINK:-$BASE/models/qwen4-dflash2}"
    # the DFlash2 hidden-state taps: patch 0001 if this checkout has it, otherwise a vLLM with PR #72364 is needed
    [ "$PRINT" = 1 ] || { [ -e "$link" ] || ln -s "$DRAFTER" "$link"
      if [ -f "$ROOT/scripts/apply_dflash2_patch.sh" ]; then bash "$ROOT/scripts/apply_dflash2_patch.sh"
      else echo "note: no patch 0001 here; --spec dflash2 needs a vLLM with PR #72364 (Qwen4Exp DFlash)" >&2; fi; }
    # drafter KV stays bf16 (drafter card); an fp8 target needs --block-size 2304 according to the recipe
    # (the 12-slot QSA ring must divide the block size; otherwise an init error at 2240).
    ARGS+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$link\",\"num_speculative_tokens\":$DFLASH_K,\"kv_cache_dtype\":\"bfloat16\"}")
    [ "$KV" = fp8 ] && ARGS+=(--block-size 2304)
    ;;
  *) echo "unknown SPEC: $SPEC" >&2; exit 2 ;;
esac
[ "${PREFIX_CACHE:-1}" = 0 ] && ARGS+=(--no-enable-prefix-caching)
# internal (P7): MAX_BATCHED -> --max-num-batched-tokens (RFC NLL protocol: 512; prompt_logprobs = full-vocab logits)
[ -n "${MAX_BATCHED:-}" ] && ARGS+=(--max-num-batched-tokens "$MAX_BATCHED")
ARGS+=("${EXTRA[@]}")

if [ "$PRINT" = 1 ]; then printf '%q ' "$VENV/bin/vllm" "${ARGS[@]}"; echo; exit 0; fi
mkdir -p "$BASE/cache"
exec "$VENV/bin/vllm" "${ARGS[@]}"
