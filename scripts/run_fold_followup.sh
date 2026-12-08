#!/usr/bin/env bash
# Check sensitivity to gallery instrument identities within official train.
set -euo pipefail
if [[ "$#" -ne 4 ]]; then
  printf 'Usage: %s PYTHON TRAIN_DATA CAP96_RUN OUTPUT\n' "$0" >&2
  exit 2
fi
python="$1"
train_data="$2"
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
followup() { run "$python" -u -m music_embeddings.followup "$@"; }
stage() { run "$python" -u -m music_embeddings.stage1 --data "$train_data" --run "$folder" "$@"; }

for fold in 0 1 2 3; do
  base="$out/fold-$fold"
  mkdir -p -- "$base"
  if [[ ! -s "$base/splits.json" ]]; then
    followup fold --original "$source_run/splits.json" --out "$base/splits.json" --index "$fold"
  fi
  for split in train dev; do
    [[ -s "$base/$split.pt" ]] || followup cache --source "$source_run" --target "$base" "$split"
  done
  common=(--bounded-stats --steps-per-epoch 158 --epochs 24)
  for method in supcon classifier; do
    folder="$base/$method"
    mkdir -p -- "$folder"
    for file in splits.json train.pt dev.pt; do
      [[ -e "$folder/$file" ]] || ln -s -- "$(realpath "$base/$file")" "$folder/$file"
    done
    [[ ! -s "$folder/metrics.json" ]] || continue
    if [[ "$method" == supcon ]]; then
      for temp in 0.1 0.2; do
        [[ -s "$folder/temp-$temp.json" ]] || stage train "${common[@]}" --temperature "$temp"
      done
      stage freeze 0.1 0.2
    else
      for lr in 0.001 0.003; do
        trial="lr-${lr}"
        [[ -s "$folder/$trial.json" ]] || stage train "${common[@]}" --temperature 0.2 \
          --objective cross-entropy --learning-rate "$lr" --trial "$trial"
      done
      stage freeze-trials lr-0.001 lr-0.003
    fi
  done
  [[ -s "$base/test.pt" ]] || followup cache --source "$source_run" --target "$base" --from-split train test
  for method in supcon classifier; do
    folder="$base/$method"
    [[ -e "$folder/test.pt" ]] || ln -s -- "$(realpath "$base/test.pt")" "$folder/test.pt"
    [[ -s "$folder/metrics.json" ]] || stage score
  done
done
