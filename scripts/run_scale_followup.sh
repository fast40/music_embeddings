#!/usr/bin/env bash
# Run from repo root after the original Stage 2 is frozen and scored.
set -euo pipefail

if [[ "$#" -ne 5 ]]; then
  printf 'Usage: %s PYTHON TRAIN_DATA TEST_DATA ORIGINAL_STAGE2 FOLLOWUP_ROOT\n' "$0" >&2
  exit 2
fi
python="$1"
train_data="$2"
test_data="$3"
original="$4"
root="$5"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1

run() {
  if [[ -n "${CS467_CUTOFF_EPOCH:-}" ]]; then
    local seconds=$((CS467_CUTOFF_EPOCH - $(date +%s)))
    (( seconds > 0 )) || return 124
    timeout -k 10 "$seconds" "$@"
  else
    "$@"
  fi
}

followup() { run "$python" -u -m music_embeddings.followup "$@"; }
stage() { run "$python" -u -m music_embeddings.stage1 --data "$test_data" --run "$folder" "$@"; }

mkdir -p "$root"/{cap24,cap96,full}
cp -- "$original/splits.json" "$root/cap24/splits.json"
if [[ ! -s "$root/full/splits.json" ]]; then
  followup nested --original "$original/splits.json" --data "$train_data" --out "$root/full/splits.json"
fi
if [[ ! -s "$root/cap96/splits.json" ]]; then
  followup nested --original "$original/splits.json" --data "$train_data" --cap 96 --out "$root/cap96/splits.json"
fi
if [[ ! -s "$root/full/train.pt" ]]; then
  run "$python" -u -m music_embeddings.stage1 --data "$train_data" --run "$root/full" prepare train
fi
if [[ ! -s "$root/cap96/train.pt" ]]; then
  followup cache --source "$root/full" --target "$root/cap96" train
fi
for label in cap24 cap96 full; do
  folder="$root/$label"
  [[ ! -e "$folder/metrics.json" ]] || continue
  if [[ "$label" == cap24 && ! -s "$folder/train.pt" ]]; then
    followup cache --source "$original" --target "$folder" train
  fi
  if [[ ! -s "$folder/dev.pt" ]]; then
    followup cache --source "$original" --target "$folder" dev
  fi
  for temp in 0.1 0.2; do
    if [[ ! -s "$folder/temp-$temp.json" ]]; then
      stage train --bounded-stats --steps-per-epoch 158 --epochs 24 --temperature "$temp"
    fi
  done
  stage freeze 0.1 0.2
done
# Lock every setting before touching either gallery for this comparison.
for label in cap24 cap96 full; do
  folder="$root/$label"
  [[ -s "$folder/metrics.json" ]] && continue
  if [[ ! -s "$folder/test.pt" ]]; then
    followup cache --source "$original" --target "$folder" test
  fi
  stage score
  followup pitch --manifest "$folder/splits.json" --embeddings "$folder/test_embeddings.pt" --out "$folder/pitch.json"
done
