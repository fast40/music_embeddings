#!/usr/bin/env bash
# A classifier or pitch-diverse model on the same pool and budget as full-long.
set -euo pipefail
if [[ "$#" -lt 4 || "$#" -gt 5 ]]; then
  printf 'Usage: %s PYTHON TEST_DATA FULL_RUN OUTPUT [classifier|pitch-diverse]\n' "$0" >&2
  exit 2
fi
python="$1"
test_data="$2"
source_run="$3"
out="$4"
method="${5:-classifier}"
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
stage() { run "$python" -u -m music_embeddings.stage1 --data "$test_data" --run "$out" "$@"; }

mkdir -p -- "$out"
for file in splits.json train.pt dev.pt; do
  [[ -e "$out/$file" ]] || ln -s -- "$(realpath "$source_run/$file")" "$out/$file"
done
if [[ ! -s "$out/metrics.json" ]]; then
  common=(--bounded-stats --steps-per-epoch 1998 --epochs 24)
  if [[ "$method" == classifier ]]; then
    for rate in 0.001 0.003; do
      trial="lr-$rate"
      [[ -s "$out/$trial.json" ]] || stage train "${common[@]}" \
        --temperature 0.2 --objective cross-entropy --learning-rate "$rate" --trial "$trial"
    done
    stage freeze-trials lr-0.001 lr-0.003
  elif [[ "$method" == pitch-diverse ]]; then
    for temp in 0.1 0.2; do
      [[ -s "$out/temp-$temp.json" ]] || stage train "${common[@]}" --temperature "$temp" --pitch-diverse
    done
    stage freeze 0.1 0.2
  else
    printf 'Unknown comparison: %s\n' "$method" >&2
    exit 2
  fi
  [[ -e "$out/test.pt" ]] || ln -s -- "$(realpath "$source_run/test.pt")" "$out/test.pt"
  stage score
fi
run "$python" -u -m music_embeddings.followup pitch --manifest "$out/splits.json" \
  --embeddings "$out/test_embeddings.pt" --out "$out/pitch.json"
