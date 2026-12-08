#!/usr/bin/env bash
# Longer full-data training run; optional fixed-temperature seed checks on dev.
set -euo pipefail
if [[ "$#" -ne 4 ]]; then
  printf 'Usage: %s PYTHON TEST_DATA FOLLOWUP_ROOT OUTPUT\n' "$0" >&2
  exit 2
fi
python="$1"
test_data="$2"
source_root="$3"
out="$4"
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
stage() { run "$python" -u -m music_embeddings.stage1 --data "$test_data" --run "$folder" "$@"; }
link_inputs() {
  mkdir -p -- "$folder"
  for file in splits.json train.pt dev.pt; do
    [[ -e "$folder/$file" ]] || ln -s -- "$(realpath "$source_root/$1/$file")" "$folder/$file"
  done
}

if [[ "${CS467_RUN_SEED_CHECKS:-0}" == 1 ]]; then
  for label in cap24 cap96 full; do
    folder="$out/seeds-$label"
    link_inputs "$label"
    for seed in 467 2027; do
      [[ -s "$folder/seed-$seed.json" ]] || stage train --bounded-stats --steps-per-epoch 158 \
        --epochs 24 --temperature 0.2 --seed "$seed" --trial "seed-$seed"
    done
  done
fi

folder="$out/full-long"
link_inputs full
# 1,998 updates draw approximately as many notes as are available in the pool.
# The balanced sampler still draws with replacement across batches.
if [[ ! -s "$folder/metrics.json" ]]; then
  for temperature in 0.1 0.2; do
    [[ -s "$folder/temp-$temperature.json" ]] || stage train --bounded-stats --steps-per-epoch 1998 \
      --epochs 24 --temperature "$temperature"
  done
  stage freeze 0.1 0.2
  [[ -e "$folder/test.pt" ]] || ln -s -- "$(realpath "$source_root/full/test.pt")" "$folder/test.pt"
  stage score
fi
run "$python" -u -m music_embeddings.followup pitch --manifest "$folder/splits.json" \
  --embeddings "$folder/test_embeddings.pt" --out "$folder/pitch.json"
