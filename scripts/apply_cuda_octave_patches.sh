#!/usr/bin/env bash
# Applies the CUDA_OCTAVE patch series (patches/0002-cuda-octave-backend.patch, 0003-cuda-octave-qwen4-qsa.patch,
# 0004-cuda-octave-qsa-sparse-kernel.patch: QSA selection inside the kernel, P5, 0005 fused gate, 0006 MTP
# embedding sharing, P6, 0007 DFlash sharing, 0008 PLE disk reader over mappings + threads, P6d,
# 0009 read the PLE rows of the next prefill chunk in the background, P6e)
# to the vLLM installation of the venv: backend CUDA_OCTAVE (sm_86) + Octave main cache in the Qwen4 QSA owner.
# Base: vLLM 16d57e9e7d2d (pinned wheel); independent of the DFlash2 patch 0001 (other files).
# Idempotent: an identical series that is already applied stays; an older version (copy under
# $SP/.octave-cuda-patches/) is reverted first, then the new one is applied. Undo: --revert.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE="${OCTAVE_BASE:-$HOME/octave-cuda-data}"
VENV="${OCTAVE_VENV:-$BASE/venv}"
SP=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
# OCTAVE_VLLM_OVERLAY=<dir> (P5): patch a private copy of the venv's vllm package in <dir> (used via PYTHONPATH,
# see serve_octave.sh) instead of the shared venv, so other runs on the same venv keep their patch state. The copy
# takes the venv's current patch state along.
if [ -n "${OCTAVE_VLLM_OVERLAY:-}" ]; then
  if [ ! -d "$OCTAVE_VLLM_OVERLAY/vllm" ]; then
    mkdir -p "$OCTAVE_VLLM_OVERLAY"
    cp -a "$SP/vllm" "$OCTAVE_VLLM_OVERLAY/"
    [ -d "$SP/.octave-cuda-patches" ] && cp -a "$SP/.octave-cuda-patches" "$OCTAVE_VLLM_OVERLAY/"
    echo "overlay created: $OCTAVE_VLLM_OVERLAY"
  fi
  SP="$OCTAVE_VLLM_OVERLAY"
fi
STATE="$SP/.octave-cuda-patches"
# P6: the whole series 0002.. in file order (0001 = DFlash2 taps, own script); one shared venv, no overlays
mapfile -t PATCHES < <(cd "$ROOT/patches" && ls 000[2-9]-*.patch)
mkdir -p "$STATE"

revert_one() {  # $1 = name; reverts it using the stored copy
  local old="$STATE/$1"
  [ -f "$old" ] || return 0
  patch -p1 -R --fuzz=0 -s -d "$SP" < "$old"
  rm -f "$old"
  echo "reverted: $1"
}

if [ "${1:-}" = "--revert" ]; then
  for ((i=${#PATCHES[@]}-1; i>=0; i--)); do revert_one "${PATCHES[$i]}"; done
  exit 0
fi

# Changed version: revert everything from the first difference on (reverse order).
first=-1
for i in "${!PATCHES[@]}"; do
  p="${PATCHES[$i]}"
  if ! cmp -s "$ROOT/patches/$p" "$STATE/$p"; then first=$i; break; fi
done
if [ "$first" = -1 ]; then echo "already applied: ${PATCHES[*]}"; exit 0; fi
for ((i=${#PATCHES[@]}-1; i>=first; i--)); do revert_one "${PATCHES[$i]}"; done

for ((i=first; i<${#PATCHES[@]}; i++)); do
  p="${PATCHES[$i]}"
  patch -p1 --fuzz=0 --dry-run -s -d "$SP" < "$ROOT/patches/$p" \
    || { echo "$p does not apply to $SP (vLLM not at the pinned commit?)" >&2; exit 1; }
  patch -p1 --fuzz=0 -s -d "$SP" < "$ROOT/patches/$p"
  cp "$ROOT/patches/$p" "$STATE/$p"
  echo "applied: $p"
done
find "$SP/vllm" -name '__pycache__' \( -path '*qwen4_exp/nvidia*' -o -path '*v1/attention*' \
  -o -path '*vllm/platforms*' \) -prune -exec rm -rf {} + 2>/dev/null || true
