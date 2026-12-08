#!/usr/bin/env bash
# Compare objective and note sampling with matched Stage 2 cap-96 data and budgets.
set -euo pipefail
if [[ "$#" -ne 4 ]]; then
  printf 'Usage: %s PYTHON TEST_DATA CAP96_RUN OUTPUT\n' "$0" >&2
  exit 2
fi
python="$1"
test_data="$2"
source_run="$3"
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

for method in classifier pitch-diverse; do
  folder="$out/$method"
  mkdir -p -- "$folder"
  for file in splits.json train.pt dev.pt; do
    [[ -e "$folder/$file" ]] || ln -s -- "$(realpath "$source_run/$file")" "$folder/$file"
  done
  [[ ! -e "$folder/metrics.json" ]] || continue
  args=(--bounded-stats --steps-per-epoch 158 --epochs 24)
  if [[ "$method" == classifier ]]; then
    [[ -s "$folder/lr1.json" ]] || stage train "${args[@]}" --temperature 0.2 --objective cross-entropy --learning-rate 0.001 --trial lr1
    [[ -s "$folder/lr3.json" ]] || stage train "${args[@]}" --temperature 0.2 --objective cross-entropy --learning-rate 0.003 --trial lr3
    stage freeze-trials lr1 lr3
  else
    [[ -s "$folder/temp-0.1.json" ]] || stage train "${args[@]}" --temperature 0.1 --pitch-diverse
    [[ -s "$folder/temp-0.2.json" ]] || stage train "${args[@]}" --temperature 0.2 --pitch-diverse
    stage freeze 0.1 0.2
  fi
done
for method in classifier pitch-diverse; do
  folder="$out/$method"
  [[ -e "$folder/test.pt" ]] || ln -s -- "$(realpath "$source_run/test.pt")" "$folder/test.pt"
  [[ -s "$folder/metrics.json" ]] || stage score
  run "$python" -u -m music_embeddings.followup pitch --manifest "$folder/splits.json" \
    --embeddings "$folder/test_embeddings.pt" --out "$folder/pitch.json"
done
