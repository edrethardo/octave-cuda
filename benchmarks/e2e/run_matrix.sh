#!/usr/bin/env bash
# End-to-end matrix: for every row of the matrix (kv spec max_len) start vLLM, measure code and prose prompts
# separately with `vllm bench serve` (single requests, REPS repetitions each), stop the server, write the manifest.
# Needs the GPU exclusively (no other process on the card):
#   bash benchmarks/e2e/run_matrix.sh
# Before: model download DONE, setup_box_venv.sh DONE, drafter download DONE (DFlash2 rows only).
#
# Environment: PREFILL_IN (P6: instead of code/prose one set "prefill" of random prompts of this length, 1 output
#           token), MATRIX (default benchmarks/e2e/matrix_p0.tsv), REPS (3), NUM_PROMPTS (8), OUT_LEN (512),
#           ONLY (regex on "kv spec max_len" for partial runs), RUN_ID (default timestamp),
#           OUT_DIR (default results/raw/<RUN_ID>), BENCH_EXTRA (more flags for vllm bench serve, P6: --save-detailed),
#           GREEDY_CHECK (1: after the bench scripts/p6w4_greedy.py -> greedy.json), ROW_START (number before the first
#           row, for single-row runs).
#           P8: CONCURRENCY (list, e.g. "1 4 8"; set -> files bench_<set>_c<c>_<tag>.json, per concurrency
#           NUM_PROMPTS_PER_C x c prompts, default 2), PROMPT_DIR (instead of benchmarks/e2e/prompts, e.g. long prompts),
#           SETS (default "code prose"); before/after every bench /metrics -> metrics_<...>_{pre,post}.txt.
#           internal: CLIENT (shell command, runs after bench/needle against the running serve; D = row dir,
#           PORT exported; rc != 0 -> client=rc<n> in status).
# Matrix columns: kv spec max_len [needle_tokens|-] [bench|nobench] [VAR=value,... (serve environment, P6)].
# kv=octave_* starts through scripts/serve_octave.sh (patch series + kernel library, P5); needle_tokens > 0
# then calls scripts/p4_e2e_client.py with a needle of this length (needle.json); nobench skips vllm bench serve.
# Output: results/raw/<RUN_ID>/<kv>_<spec>_<len>/{server.log,serve_cmd.txt,bench_*.json,gpu.csv,rss.csv,swap.csv,status}
#           results/manifest.json (one entry per configuration).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
[ -f "$ROOT/config/local.env" ] && . "$ROOT/config/local.env"
BASE="${OCTAVE_BASE:-$HOME/octave-cuda-data}"
VENV="${OCTAVE_VENV:-$BASE/venv}"
MODEL="${OCTAVE_MODEL:-$BASE/models/Qwen4-35B-A3B-int4-AutoRound}"
MATRIX="${MATRIX:-$ROOT/benchmarks/e2e/matrix_p0.tsv}"
REPS="${REPS:-3}" NUM_PROMPTS="${NUM_PROMPTS:-8}" OUT_LEN="${OUT_LEN:-512}" ONLY="${ONLY:-.}"
PORT="${OCTAVE_PORT:-8011}"
READY_TIMEOUT="${READY_TIMEOUT:-1200}"   # model card: start 4-5 min; margin for cold caches
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
OUT="${OUT_DIR:-$ROOT/results/raw/$RUN_ID}"
mkdir -p "$OUT"
# "DONE" (logs of older download-script versions carry the German marker)
grep -qE '(DONE|FER''TIG) ' "$MODEL/.download.log" 2>/dev/null || { echo "model download not DONE ($MODEL)"; exit 3; }

server_pid=""; mon_pids=(); i="${ROW_START:-0}"
cleanup() {
  [ -n "$server_pid" ] && kill -TERM -- "-$server_pid" 2>/dev/null
  for p in "${mon_pids[@]}"; do kill "$p" 2>/dev/null; done
  sleep 5; [ -n "$server_pid" ] && kill -KILL -- "-$server_pid" 2>/dev/null
  server_pid=""; mon_pids=()
}
trap cleanup EXIT INT TERM

serve_cmd() {  # $1 kv, $2 spec, $3 maxlen, more: --print
  local kv=$1 spec=$2 len=$3; shift 3
  case "$kv" in
    # internal: OCTAVE_SERVE_DIRECT=1 serves octave_* through serve_baseline.sh without applying the patch series
    # (the vLLM package already carries the backend, e.g. an overlay via OCTAVE_VLLM_OVERLAY)
    octave_*) if [ -n "${OCTAVE_SERVE_DIRECT:-}" ]; then
                bash "$ROOT/scripts/serve_baseline.sh" --kv auto --spec "$spec" --max-len "$len" --port "$PORT" "$@" \
                  -- --kv-cache-dtype "$kv"
              else
                bash "$ROOT/scripts/serve_octave.sh" --kv "$kv" --spec "$spec" --max-len "$len" --port "$PORT" "$@"
              fi ;;
    *) bash "$ROOT/scripts/serve_baseline.sh" --kv "$kv" --spec "$spec" --max-len "$len" --port "$PORT" "$@" ;;
  esac
}
export -f serve_cmd; export ROOT PORT

while read -r kv spec maxlen needle bench envs <&3; do
  case "$kv" in ''|\#*) continue ;; esac
  echo "$kv $spec $maxlen" | grep -Eq "$ONLY" || continue
  i=$((i + 1)); name="$(printf %02d "$i")_${kv}_${spec}_${maxlen}"; d="$OUT/$name"; mkdir -p "$d"
  echo "$(date -Is) == $name"
  needle="${needle:--}"; bench="${bench:-bench}"
  envs="${envs:--}"; [ "$envs" = - ] && envs=""
  # P8: print with the row's environment (MAX_NUM_SEQS, CG_MAX, ...), so serve_cmd.txt shows the real flags
  env ${envs//,/ } bash -c 'serve_cmd "$@"' _ "$kv" "$spec" "$maxlen" --print > "$d/serve_cmd.txt"
  [ -n "$envs" ] && echo "env: $envs" >> "$d/serve_cmd.txt"
  # own process group, so the whole tree can be stopped
  setsid env ${envs//,/ } bash -c 'serve_cmd "$@"' _ "$kv" "$spec" "$maxlen" > "$d/server.log" 2>&1 &
  server_pid=$!
  nvidia-smi --query-gpu=timestamp,memory.used,power.draw,clocks.sm,temperature.gpu --format=csv,noheader,nounits \
    -lms 1000 > "$d/gpu.csv" 2>/dev/null & mon_pids+=($!)
  ( while kill -0 "$server_pid" 2>/dev/null; do
      kb=$(ps -o rss= -g "$server_pid" 2>/dev/null | awk '{s+=$1} END {print s+0}')
      echo "$(date +%s) $kb"; sleep 2
    done ) > "$d/rss.csv" & mon_pids+=($!)
  # available RAM, swap total, swap free (kB): spot swap storms
  ( while kill -0 "$server_pid" 2>/dev/null; do
      echo "$(date +%s) $(awk '/^MemAvailable|^SwapTotal|^SwapFree/ {printf "%s ", $2}' /proc/meminfo)"; sleep 2
    done ) > "$d/swap.csv" & mon_pids+=($!)

  ok=0; t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "$READY_TIMEOUT" ]; do
    kill -0 "$server_pid" 2>/dev/null || break
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { ok=1; break; }
    sleep 5
  done
  echo "startup_s=$(( $(date +%s) - t0 ))" > "$d/status"
  if [ "$ok" != 1 ]; then
    echo "status=start_failed" >> "$d/status"; tail -5 "$d/server.log"
    cleanup; python3 "$ROOT/scripts/write_manifest.py" "$d" "$kv" "$spec" "$maxlen"; continue
  fi
  # one warm-up request per set (not counted)
  sets="${SETS:-code prose}"; [ -n "${PREFILL_IN:-}" ] && sets=prefill; [ "$bench" = nobench ] && sets=""
  pdir="${PROMPT_DIR:-$ROOT/benchmarks/e2e/prompts}"
  for set in $sets; do
   for conc in ${CONCURRENCY:-1}; do
    for rep in $(seq 0 "$REPS"); do
      tag=$([ "$rep" = 0 ] && echo warmup || echo "r$rep")
      n="$NUM_PROMPTS"
      if [ -n "${CONCURRENCY:-}" ]; then  # P8: one warm-up per set (first concurrency only), names carry c
        [ "$rep" = 0 ] && [ "$conc" != "${CONCURRENCY%% *}" ] && continue
        n=$(( conc * ${NUM_PROMPTS_PER_C:-2} )); tag="c${conc}_$tag"
      fi
      [ "$rep" = 0 ] && n=1
      curl -sf "http://127.0.0.1:$PORT/metrics" 2>/dev/null | grep '^vllm:' > "$d/metrics_${set}_${tag}_pre.txt"
      if [ "$set" = prefill ]; then  # P6: random prompts of PREFILL_IN tokens, 1 output token (TTFT = prefill)
        data=(--dataset-name random --random-input-len "$PREFILL_IN" --random-output-len 1 --random-range-ratio 0)
      else
        data=(--dataset-name custom --dataset-path "$pdir/$set.jsonl" --custom-output-len "$OUT_LEN")
      fi
      "$VENV/bin/vllm" bench serve --backend openai-chat --endpoint /v1/chat/completions \
        --base-url "http://127.0.0.1:$PORT" --model "$MODEL" --served-model-name qwen4-35b-a3b --trust-remote-code \
        "${data[@]}" --num-prompts "$n" \
        --max-concurrency "$conc" --request-rate inf --temperature 0 --seed "$rep" --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95 \
        --save-result --result-dir "$d" --result-filename "bench_${set}_${tag}.json" ${BENCH_EXTRA:-} \
        > "$d/bench_${set}_${tag}.log" 2>&1 || echo "bench_${set}_${tag}=rc$?" >> "$d/status"
      curl -sf "http://127.0.0.1:$PORT/metrics" 2>/dev/null | grep '^vllm:' > "$d/metrics_${set}_${tag}_post.txt"
    done
   done
  done
  if [ "$needle" != - ] && [ "$needle" -gt 0 ]; then
    "$VENV/bin/python" "$ROOT/scripts/p4_e2e_client.py" --port "$PORT" --out "$d/needle.json" \
      --needle-tokens "$needle" > "$d/needle.log" 2>&1 || echo "needle=rc$?" >> "$d/status"
  fi
  if [ -n "${GREEDY_CHECK:-}" ]; then  # P6: greedy outputs (reasoning + content) for the spec-decode sanity check
    "$VENV/bin/python" "$ROOT/scripts/p6w4_greedy.py" --port "$PORT" --out "$d/greedy.json" \
      > "$d/greedy.log" 2>&1 || echo "greedy=rc$?" >> "$d/status"
  fi
  if [ -n "${CLIENT:-}" ]; then  # internal: free-form client against the running serve (output in the row dir)
    D="$d" bash -c "$CLIENT" > "$d/client.log" 2>&1 || echo "client=rc$?" >> "$d/status"
  fi
  kill -0 "$server_pid" 2>/dev/null || echo "server_died_before_stop=1" >> "$d/status"
  echo "status=done" >> "$d/status"
  cleanup
  # never two vLLM instances: no serve process may be left after the stop
  sleep 3; left=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  left=$((left + $(pgrep -fc "$VENV/bin/vllm serve" || true))); echo "gpu_procs_left_after_stop=$left" >> "$d/status"
  [ "$left" = 0 ] || { echo "GPU/vLLM process left over, aborting"; exit 4; }
  python3 "$ROOT/scripts/write_manifest.py" "$d" "$kv" "$spec" "$maxlen"
done 3< "$MATRIX"
python3 "$ROOT/scripts/collect_results.py" "$OUT" > "$OUT/summary.csv" && echo "$(date -Is) DONE $OUT"
