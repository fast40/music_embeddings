# Log: classifier-CNN pipeline (branch `classifier`)

Running record of everything needed to write the final report. Newest entries at
the bottom of each section. Times are PST, 2026-12-07.

## Setup

- Machine: RTX 3090 Ti 24 GB, 24 CPU cores, 31 GB RAM. torch 2.15.0+cu132,
  torchaudio 2.11.1, Python 3.14.
- Branch `classifier` created from `origin/audio-words` (`2945d44`, the midterm code).
- Data: full NSynth jsonwav (train / valid / test) downloaded 18:14–18:26 to
  `/mnt/old-ubuntu/nsynth-data`; the repo's `data` is a symlink to it.

## Dataset facts (verified from `examples.json`)

| Split | Clips | Instruments |
|---|---|---|
| train | 289,205 | 953 |
| valid | 12,678 | 53 |
| test | 4,096 | 53 |

- Instrument overlap: valid∩test = **53/53**, train∩test = 0, train∩valid = 0.
  So `valid` can't be used for training or tuning without leaking test instruments.
  All tuning uses dev instruments carved out of `train`.

## Fixes to midterm code

- **`evaluate()` self-match bug** (commit `715824d`). The query was set to `-inf`
  similarity, which sorted it last but still counted it as a relevant item. So
  every query had one extra positive at the bottom of the ranking. This slightly
  deflated mAP and R@10 for every method. Fix: drop the last column of the ranking.
  Verified on a toy case: perfect embeddings now give mAP = 1.0 and R@10 = 1.0.
- **Midterm report wording to correct in the final:**
  - The fit/eval split alternates instruments by sorted name
    (`instruments[::2]` / `[1::2]`), not "in half."
  - Metrics are averaged over queries, so instruments with more notes count *more*
    (the midterm said the opposite).
  - Table 2 is P@1 by family, not "top-1 accuracy."

## Runs

(added as they finish)
