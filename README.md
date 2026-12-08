# music_embeddings

## Data

NSynth, jsonwav format: one `examples.json` plus an `audio/` folder per split.
16 kHz, 4 s, int16 mono WAV. ~39 GB unpacked for all splits.

```bash
./scripts/download_nsynth.sh --split test   # 349 MB, ~20 s
./scripts/download_nsynth.sh                # all splits, ~24 GB
ls data/nsynth-test/                        # examples.json + audio/
```

| Split | Download | Unpacked |
| ----- | -------- | -------- |
| test  | 349 MB   | 524 MB   |
| valid | 1.1 GB   | 1.5 GB   |
| train | 24 GB    | 37 GB    |

Re-running skips archives and unpacked splits. `--no-extract` leaves tarballs
packed. Checksums are optional: add `scripts/nsynth.sha256` with one
`<sha256>  <filename>` per line.

## Dev

```bash
uv sync
uv run python -c "import music_embeddings"
```

## Reproduce the final retrieval experiments

Run from the repository root at the delivered local `main` revision. Record
`git rev-parse HEAD` with the run. Keep data, the environment, and run outputs
on a drive with room for the archives and feature caches. The primary result
uses the official NSynth **test archive** only, but its train/dev/held-out
partitions are our own instrument-disjoint split within that archive.

The results were generated on an RTX 3090 with Python 3.13.11, PyTorch
2.8.0+cu128, torchaudio 2.8.0+cu128, NumPy 2.3.3, SoundFile 0.14.0, and
tqdm 4.67.1. Matplotlib 3.11.1 generates the error figure. These commands use
that setup directly rather than the newer environment in `pyproject.toml`.
For a CUDA 12.8 machine with a compatible NVIDIA driver:

```bash
python3.13 -m venv .venv/final
source .venv/final/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0
python -m pip install numpy==2.3.3 soundfile==0.14.0 tqdm==4.67.1 matplotlib==3.11.1 pytest==9.2.0
export PYTHONPATH="$PWD/src"
python -m pytest -q
```

On a host where the matching Torch is already installed, make the venv with
`--system-site-packages` and install only the matching torchaudio wheel with
`--no-deps` to keep the system Torch. The training script uses AMP on CUDA;
small numerical differences are possible across GPUs and software versions.

### Primary split: 22 train / 5 dev / 26 held out

```bash
./scripts/download_nsynth.sh --split test
TEST="$PWD/data/nsynth-test"
RUN="$PWD/runs/stage1"
WORDS="$PWD/runs/audio_words"

python -m music_embeddings.stage1 --data "$TEST" --run "$RUN" split
python -m music_embeddings.stage1 --data "$TEST" --run "$RUN" prepare train dev
python -m music_embeddings.stage1 --data "$TEST" --run "$RUN" smoke
python -m music_embeddings.stage1 --data "$TEST" --run "$RUN" train --temperature 0.1 --epochs 30
python -m music_embeddings.stage1 --data "$TEST" --run "$RUN" train --temperature 0.2 --epochs 30
python -m music_embeddings.stage1 --data "$TEST" --run "$RUN" freeze 0.1 0.2
python -m music_embeddings.stage1 --data "$TEST" --run "$RUN" prepare test

# Reuse the trusted mid-point files in "$WORDS" if available. To regenerate:
OMP_NUM_THREADS=4 python -m music_embeddings.audio_corpus --data-dir "$TEST" --workdir "$WORDS" --k 512 --iters 25 --seed 0
python scripts/run_engine.py --workdir "$WORDS"

python -m music_embeddings.stage1 --data "$TEST" --run "$RUN" score --audio-words "$WORDS"
python scripts/report_assets.py --run "$RUN" --out "$RUN/assets" --example-data "$TEST"
```

The `split` command writes the exact note IDs and instrument assignments.
The five dev instruments are chosen with seed 1337 from the original 27
fit instruments; there are no caps or clip filters. Run scoring only after
selection has been frozen. `selection.json` captures both dev settings and
the checkpoint hash; `metrics.json` and `analysis.json` record corrected
held-out results, a seeded sample of dev queries, and per-family errors.
The report tables, example IDs, and spectrogram come from `assets/`. Reuse
only trusted legacy audio-word artifacts (`clips.pt`, `codebook.pt`,
`embeddings.pt`, `embeddings.pt.stoi`); the old checkpoint is a serialized
PyTorch object. The saved model uses all 27 original fit instruments, while
the CNN fits on 22; both leave all 26 evaluation instruments out of fitting.

### Scale-up: official train archive and full test archive

Run after the primary experiment. The official test instruments are unseen
by this fit but are not a fresh holdout for the project as a whole. Do not
select settings from either held-out table. The scale-up uses only
instruments with at least 10 train clips, with seeded caps of 24 clips per
training instrument and 20 per dev instrument.

```bash
# Use an unsynced storage location if experiment directories are shared.
mkdir -p data
curl -fL --retry 3 -C - -o data/nsynth-train.jsonwav.tar.gz.part \
  https://storage.googleapis.com/download.magenta.tensorflow.org/datasets/nsynth/nsynth-train.jsonwav.tar.gz
gzip -t data/nsynth-train.jsonwav.tar.gz.part
mv data/nsynth-train.jsonwav.tar.gz.part data/nsynth-train.jsonwav.tar.gz
tar -xzf data/nsynth-train.jsonwav.tar.gz -C data

TRAIN="$PWD/data/nsynth-train"
SCALE="$PWD/runs/stage2"
python -m music_embeddings.stage1 --data "$TEST" --run "$SCALE" scale-split --nsynth-train "$TRAIN" --train-cap 24 --dev-cap 20
python -m music_embeddings.stage1 --data "$TRAIN" --run "$SCALE" prepare train dev
python -m music_embeddings.stage1 --data "$TEST" --run "$SCALE" train --temperature 0.1 --epochs 12
python -m music_embeddings.stage1 --data "$TEST" --run "$SCALE" train --temperature 0.2 --epochs 12
python -m music_embeddings.stage1 --data "$TEST" --run "$SCALE" freeze 0.1 0.2
python -m music_embeddings.stage1 --data "$TEST" --run "$SCALE" prepare test
python -m music_embeddings.stage1 --data "$TEST" --run "$SCALE" score
python scripts/report_assets.py --run "$SCALE" --out "$SCALE/assets"
```

### Follow-up: matched training budgets and different-pitch retrieval

Run after the two original experiments. `TRAIN`, `TEST`, `RUN`, and `SCALE`
are defined above. The follow-up keeps all 839 fitting instrument IDs and the
same development and test clips. The 24-, 96-, and uncapped training pools
are nested; all three use the same 3,792-update budget per temperature and
freeze the highest development mAP checkpoint. The classification and
pitch-diverse comparisons in the report use the uncapped pool and the same
47,952-update maximum as the longer SupCon run. These runs hold about 10 GB
of half-precision training features on the GPU and compute normalization
statistics on training data only.

```bash
FOLLOW="$PWD/runs/followup"
PYTHON_BIN=$(command -v python)
bash scripts/run_scale_followup.sh "$PYTHON_BIN" "$TRAIN" "$TEST" "$SCALE" "$FOLLOW"
bash scripts/run_budget_followup.sh "$PYTHON_BIN" "$TEST" "$FOLLOW" "$FOLLOW/budget"
bash scripts/run_fold_followup.sh "$PYTHON_BIN" "$TRAIN" "$FOLLOW/cap96" "$FOLLOW/folds"
bash scripts/run_long_classifier.sh "$PYTHON_BIN" "$TEST" "$FOLLOW/full" "$FOLLOW/budget/full-classifier"
bash scripts/run_long_classifier.sh "$PYTHON_BIN" "$TEST" "$FOLLOW/full" "$FOLLOW/budget/full-pitch" pitch-diverse

# Pitch and reference-gallery results quoted in the report.
for model in full-long full-classifier; do
  model_run="$FOLLOW/budget/$model"
  python -m music_embeddings.followup octave --manifest "$model_run/splits.json" --embeddings "$model_run/test_embeddings.pt" --out "$model_run/octave.json"
  python -m music_embeddings.followup prototypes --manifest "$model_run/splits.json" --embeddings "$model_run/test_embeddings.pt" --out "$model_run/prototypes.json"
done
python scripts/summarize_followup.py --root "$FOLLOW" --original "$SCALE" --out "$FOLLOW/assets"
```

The long-run scripts also save different-pitch scores in each model's
`pitch.json`. The octave check imposes a gap of at least 12 MIDI semitones and
excludes queries without eligible positives. Both checks recompute AP and
recall after filtering. The diagnostic outputs include MFCC scores on the same
gallery. The follow-ups reuse this gallery, so treat their scores as matched
comparisons, not independent test results. The summary records the distinct
notes drawn by each selected checkpoint. The within-train folds reserve 80
fitting instruments per fold and score 20 notes per reserved instrument,
using the original dev IDs for model selection.

#### Optional diagnostics

These checks are recorded in the run ledger but are not required to reproduce
the report. Rerun the summary command after them to include the extra runs.

```bash
bash scripts/run_method_followup.sh "$PYTHON_BIN" "$TEST" "$FOLLOW/cap96" "$FOLLOW/methods"
CS467_RUN_SEED_CHECKS=1 bash scripts/run_budget_followup.sh "$PYTHON_BIN" "$TEST" "$FOLLOW" "$FOLLOW/budget"

# Repeat the dev-selected long schedule with two additional seeds, dev only.
TEMP=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"]["config"]["temperature"])' "$FOLLOW/budget/full-long/selection.json")
mkdir -p "$FOLLOW/budget/full-seeds"
for file in splits.json train.pt dev.pt; do
  [ -e "$FOLLOW/budget/full-seeds/$file" ] || ln -s "$FOLLOW/full/$file" "$FOLLOW/budget/full-seeds/$file"
done
for seed in 467 2027; do
  python -m music_embeddings.stage1 --data "$TEST" --run "$FOLLOW/budget/full-seeds" train --bounded-stats --epochs 24 --steps-per-epoch 1998 --seed "$seed" --temperature "$TEMP" --trial "seed-$seed"
done

python -m music_embeddings.followup pitch --manifest "$RUN/splits.json" --embeddings "$RUN/test_embeddings.pt" --out "$FOLLOW/stage1-pitch.json"
python -m music_embeddings.followup pitch --manifest "$SCALE/splits.json" --embeddings "$SCALE/test_embeddings.pt" --out "$FOLLOW/stage2-pitch.json"
python -m music_embeddings.followup octave --manifest "$SCALE/splits.json" --embeddings "$SCALE/test_embeddings.pt" --out "$FOLLOW/stage2-octave.json"
python -m music_embeddings.followup prototypes --manifest "$SCALE/splits.json" --embeddings "$SCALE/test_embeddings.pt" --out "$FOLLOW/stage2-prototypes.json"
python -m music_embeddings.followup time-mfcc --manifest "$SCALE/splits.json" --data "$TEST" --out "$FOLLOW/stage2-time-mfcc.json"
```
