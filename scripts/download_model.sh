#!/usr/bin/env bash
# Downloads the checkpoint MKRWW/Qwen4-35B-A3B-int4-AutoRound at a fixed commit (41 files, 41.6 GB = 38.8 GiB, of
# which 20.5 GB are the fp8 PLE/Engram tables in ple-fp8-*.safetensors that vLLM reads from disk).
# Resumable (curl -C -), checks size and SHA-256 (LFS) per file; marker <file>.ok, log $DEST/.download.log.
# Detached and niced:  systemd-run --user --unit=octave-dl-model --collect -p Nice=10 \
#                        env OCTAVE_BASE=$OCTAVE_BASE bash scripts/download_model.sh
# Done = line "DONE all files ok" in the log. An existing copy can be linked instead (ln -s <dir> $DEST).
set -u
REPO="MKRWW/Qwen4-35B-A3B-int4-AutoRound"
REV="${REV:-388cfc71a7eaa91d8e6d71f9c4f9600b4b29478f}"
DEST="${DEST:-${OCTAVE_BASE:-$HOME/octave-cuda-data}/models/Qwen4-35B-A3B-int4-AutoRound}"
LIST="$(dirname "$0")/model_files.tsv"   # name<TAB>size<TAB>sha256 (empty = no LFS)
LOG="$DEST/.download.log"
mkdir -p "$DEST" && touch "$DEST/.probe" && rm -f "$DEST/.probe" || { echo "not writable: $DEST"; exit 1; }
echo "download log: $LOG"
exec >>"$LOG" 2>&1
echo "$(date -Is) start rev=$REV"
fail=0
while IFS=$'\t' read -r name size sha; do
  [ -n "$name" ] || continue
  f="$DEST/$name"; mkdir -p "$(dirname "$f")"
  if [ -f "$f.ok" ]; then continue; fi
  for try in 1 2 3 4 5 6 7 8; do
    have=$( [ -f "$f" ] && stat -c%s "$f" || echo 0 )
    [ "$have" = "$size" ] && break
    [ "$have" -gt "$size" ] 2>/dev/null && rm -f "$f"
    curl -fL --retry 5 --speed-limit 20000 --speed-time 120 -C - -o "$f" \
      "https://huggingface.co/$REPO/resolve/$REV/$name" || echo "$(date -Is) curl rc=$? $name try=$try"
  done
  have=$( [ -f "$f" ] && stat -c%s "$f" || echo 0 )
  if [ "$have" != "$size" ]; then echo "$(date -Is) MISSING $name $have/$size"; fail=1; continue; fi
  if [ -n "$sha" ]; then
    got=$(sha256sum "$f" | cut -d' ' -f1)
    if [ "$got" != "$sha" ]; then echo "$(date -Is) SHA MISMATCH $name"; rm -f "$f"; fail=1; continue; fi
  fi
  touch "$f.ok"; echo "$(date -Is) ok $name ($size B)"
done < "$LIST"
if [ "$fail" = 0 ]; then echo "$(date -Is) DONE all files ok"; else echo "$(date -Is) INCOMPLETE"; exit 1; fi
