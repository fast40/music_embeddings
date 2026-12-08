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

## Reproduce the final results (branch `classifier`)

Dataset: [NSynth](https://magenta.tensorflow.org/datasets/nsynth), jsonwav format,
downloaded with `scripts/download_nsynth.sh` into `data/`. Tested with Python 3.14,
torch 2.15 (CUDA), torchaudio 2.11 on one RTX 3090 Ti. All commands run from the
repo root. Splits are recreated deterministically from the seeds below; result
summaries (config, per-epoch dev history, metrics, error analysis) are committed
under `results/`.

```bash
uv sync
./scripts/download_nsynth.sh --split test --split train

# 1. Mid-point baselines with the fixed evaluator (26 eval instruments)
uv run python src/music_embeddings/audio_corpus.py --data-dir data/nsynth-test --workdir runs/midterm_rerun
uv run python scripts/run_engine.py --workdir runs/midterm_rerun
uv run python src/music_embeddings/retrieval.py --workdir runs/midterm_rerun --data-dir data/nsynth-test

# 2. Log-mel caches (80x251, mid-point settings)
uv run python -m music_embeddings.features --data-dir data/nsynth-test  --out runs/cache/test
uv run python -m music_embeddings.features --data-dir data/nsynth-train --out runs/cache/train_cap100 --cap 100 --min-notes 10 --seed 0

# 3. MFCC (53 and 26 instruments) and audio-word baselines, saved for analysis
uv run python scripts/baselines.py

# 4. Classifier CNN, mid-point protocol (22 train / 5 dev / 26 eval); dev experiments
uv run python -m music_embeddings.classifier --protocol midterm --run runs/clf_mid_lr1e-3 --epochs 30
uv run python -m music_embeddings.classifier --protocol midterm --run runs/clf_mid_lr3e-4 --epochs 30 --lr 3e-4
uv run python -m music_embeddings.classifier --protocol midterm --run runs/clf_mid_lr1e-3_ps2 --epochs 30 --pitch-shift 2
uv run python -m music_embeddings.classifier --protocol midterm --run runs/clf_mid_lr3e-4_ps2 --epochs 30 --lr 3e-4 --pitch-shift 2
uv run python -m music_embeddings.classifier --protocol midterm --run runs/clf_mid_lr1e-3_seed1 --epochs 30 --seed 1
uv run python -m music_embeddings.classifier --protocol midterm --run runs/clf_mid_lr1e-3_seed2 --epochs 30 --seed 2

# 5. Classifier CNN, full protocol (839 train / 114 dev train-split instruments; 53 test instruments)
uv run python -m music_embeddings.classifier --protocol full --run runs/clf_full_cap100_lr1e-3 --epochs 30
uv run python -m music_embeddings.classifier --protocol full --run runs/clf_full_cap100_lr3e-4 --epochs 30 --lr 3e-4
uv run python -m music_embeddings.classifier --protocol full --run runs/clf_full_cap100_lr1e-3_ps2 --epochs 30 --pitch-shift 2

# 5b. Chosen settings (lr 3e-4) on ALL clips of the 839 train instruments; same dev clips as above
uv run python -m music_embeddings.features --data-dir data/nsynth-train --out data/cache/train_all --cap 0 --min-notes 10 --seed 0
uv run python -m music_embeddings.classifier --protocol full --run runs/clf_full_all_lr3e-4 --train-cache data/cache/train_all --dev-cache runs/cache/train_cap100 --epochs 30 --lr 3e-4
uv run python -m music_embeddings.classifier --protocol full --run runs/clf_full_all_lr3e-4_seed1 --train-cache data/cache/train_all --dev-cache runs/cache/train_cap100 --epochs 30 --lr 3e-4 --seed 1   # different split AND init
uv run python -m music_embeddings.classifier --protocol full --run runs/clf_full_all_lr3e-4_init1 --train-cache data/cache/train_all --dev-cache runs/cache/train_cap100 --epochs 30 --lr 3e-4 --seed 1 --split-seed 1337   # init only

# 5b2. Capacity check: 2x wider CNN on the capped data
uv run python -m music_embeddings.classifier --protocol full --run runs/clf_full_cap100_lr3e-4_w2 --epochs 30 --lr 3e-4 --width 2

# 5b3. 2x wider CNN on all clips (tied on dev, not selected)
uv run python -m music_embeddings.classifier --protocol full --run runs/clf_full_all_lr3e-4_w2 --train-cache data/cache/train_all --dev-cache runs/cache/train_cap100 --epochs 30 --lr 3e-4 --width 2

# 5c. Ablation: number of training instruments (25 / 100 / 300; 839 is clf_full_cap100_lr3e-4)
for k in 25 100 300; do
  uv run python -m music_embeddings.classifier --protocol full --run runs/clf_ninst${k}_cap100_lr3e-4 --epochs 30 --lr 3e-4 --max-train-instruments $k
done

# 6. Error analysis (writes <file>.analysis.md next to each embeddings file)
uv run python scripts/analysis.py runs/clf_full_cap100_lr1e-3/test_embeddings.pt runs/baselines/mfcc_53/test_embeddings.pt runs/baselines/mfcc_26/test_embeddings.pt
uv run python scripts/analysis.py runs/clf_full_cap100_lr3e-4/test_embeddings.pt runs/clf_full_cap100_lr3e-4/dev_embeddings.pt --examples 10
uv run python scripts/analysis.py runs/clf_full_all_lr3e-4/test_embeddings.pt runs/clf_full_all_lr3e-4/dev_embeddings.pt --examples 10
uv run python scripts/analysis.py runs/baselines/audioword_26/test_embeddings.pt runs/clf_mid_lr1e-3/test_embeddings.pt

# 6b. Which layer makes the best fingerprint (pooled vs logits vs softmax)
uv run python scripts/layer_check.py --run runs/clf_full_all_lr3e-4

# 7. Figures (results/figures/)
uv run python scripts/figures.py --runs runs/clf_full_cap100_lr1e-3 runs/clf_full_cap100_lr3e-4 runs/clf_full_cap100_lr1e-3_ps2 \
  --embeddings runs/clf_full_cap100_lr3e-4/test_embeddings.pt --notes string_acoustic_071-047-025 bass_electronic_027-061-127
uv run python scripts/figures.py --scaling-runs runs/clf_ninst25_cap100_lr3e-4 runs/clf_ninst100_cap100_lr3e-4 \
  runs/clf_ninst300_cap100_lr3e-4 runs/clf_full_cap100_lr3e-4 --mfcc-metrics runs/baselines/mfcc_53/metrics.json
```

Each classifier run writes `config.json` (settings, split sizes), `history.json`
(per-epoch train loss/accuracy and dev retrieval metrics), `best.pt` (checkpoint
with the best dev mAP), `test_embeddings.pt`, `dev_embeddings.pt`, and
`metrics.json` (held-out scores of the best-dev checkpoint).
