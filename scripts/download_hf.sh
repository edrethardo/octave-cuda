#!/usr/bin/env bash
# Downloads one Hugging Face repo revision file by file (same pattern as download_model.sh):
# resumable (curl -C -), checks size and SHA-256 (LFS) per file, marker <file>.ok, log $DEST/.download.log.
# Required environment: REPO, REV (full commit), DEST, LIST (name<TAB>size<TAB>sha256, empty = no LFS).
# Example, DFlash2 drafter (Apache-2.0 since revision 162f0a55; niced, detached):
#   systemd-run --user --unit=octave-dl-drafter --collect -p Nice=10 \
#     -E REPO=RadixArk/Qwen4-35B-A3B-Dflash2 -E REV=162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
#     -E DEST=$OCTAVE_BASE/models/Qwen4-35B-A3B-Dflash2 -E LIST=<repo>/scripts/drafter_files.tsv \
#     bash <repo>/scripts/download_hf.sh
# (-E NAME without a value does NOT take over the shell variable: "Invalid environment block")
set -u
: "${REPO:?REPO missing}" "${REV:?REV missing}" "${DEST:?DEST missing}" "${LIST:?LIST missing}"
LOG="$DEST/.download.log"
mkdir -p "$DEST" && touch "$DEST/.probe" && rm -f "$DEST/.probe" || { echo "not writable: $DEST"; exit 1; }
exec >>"$LOG" 2>&1
echo "$(date -Is) start repo=$REPO rev=$REV"
fail=0
while IFS=$'\t' read -r name size sha; do
  [ -n "$name" ] || continue
  f="$DEST/$name"; mkdir -p "$(dirname "$f")"
  if [ -f "$f.ok" ]; then continue; fi
  for try in 1 2 3 4 5 6 7 8; do
    have=$( [ -f "$f" ] && stat -c%s "$f" || echo 0 )
    [ "$have" = "$size" ] && break
    [ "$have" -gt "$size" ] 2>/dev/null && rm -f "$f"
    # -sS: no progress bar in the log (it bloats it); progress = file size
    curl -sSfL --retry 5 --speed-limit 20000 --speed-time 120 -C - -o "$f" \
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
