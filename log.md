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

### Corrected mid-point baselines (18:35, `runs/midterm_rerun`)

Mid-point protocol: NSynth test split, 53 instruments sorted by name, alternating
`[::2]` → 27 fit (2,175 clips) / `[1::2]` → 26 eval (1,921 clips). Fixed evaluator.

| Method | mAP | P@1 | P@5 | P@10 | R@10 |
|---|---|---|---|---|---|
| MFCC mean+std kNN (published mid-point) | 0.342 | 0.902 | 0.772 | 0.670 | 0.091 |
| MFCC mean+std kNN (**fixed evaluator**) | **0.346** | 0.902 | 0.772 | 0.670 | 0.092 |
| Audio-word skip-gram (published mid-point) | 0.196 | 0.561 | 0.391 | 0.327 | 0.044 |
| Audio-word skip-gram (**fixed evaluator, retrained**) | **0.200** | 0.550 | 0.391 | 0.325 | 0.044 |

- MFCC is deterministic, so the change is purely the evaluator fix.
- Audio-words were retrained (k-means seed 0, word2vec seed 1337) because the
  mid-point artifacts weren't on this machine. Word2vec ran on GPU this time
  (the mid-point ran on CPU), so small differences come from GPU randomness too.
- Audio-word timings this run: k-means 4.4 s, corpus 8 s, whole pipeline 30 s.
- Audio-words were fit on all 27 fit instruments; the CNN below trains on 22 of
  them. All 26 eval instruments are held out from both.

### Classifier CNN, mid-point protocol ("easy win", 18:45–18:50)

**Split:** 27 fit instruments → every 6th (sorted) is dev → **22 train
(1,803 clips) / 5 dev (372 clips)**. Final score on the same **26 eval
instruments (1,921 clips)** as the baselines above.
Dev instruments (`fit[::6]`): bass_electronic_018, brass_acoustic_016,
keyboard_acoustic_004, organ_electronic_007, string_acoustic_057.

**Model:** 4 blocks, each [conv3×3 → BN → ReLU → conv3×3 → BN → ReLU →
maxpool 2×2], channels 32/64/128/256 (8 conv layers total, ~1.18M params).
Fingerprint = mean over the remaining time×freq grid → 256-d, L2-normalized.
Training-only head: dropout 0.2 → linear 256→N classes. Cross-entropy loss.
Input = log-mel 80×251 (mid-point settings), standardized with one scalar
mean/std from training clips. AdamW (wd 1e-4), OneCycle LR (10% warmup, cosine
decay), batch 128, bf16 autocast, 30 epochs. Best epoch chosen by **dev mAP**
(retrieval), not classification accuracy.

**Sanity check:** training accuracy reaches 1.000 by epoch 27, so the model can
fit its training data (course FAQ check). Whole run: **16 seconds** on the 3090 Ti.

**Dev experiments** (selection by dev mAP only; dev = 5 instruments, so random
mAP on dev is ~0.2 and the dev numbers are noisy):

| Run | lr | pitch shift (±mel bins) | seed | best epoch | **dev mAP** |
|---|---|---|---|---|---|
| clf_mid_lr1e-3 | 1e-3 | 0 | 1337 | 17 | **0.931** ← chosen |
| clf_mid_lr3e-4 | 3e-4 | 0 | 1337 | 17 | 0.892 |
| clf_mid_lr1e-3_ps2 | 1e-3 | 2 | 1337 | 23 | 0.849 |
| clf_mid_lr3e-4_ps2 | 3e-4 | 2 | 1337 | 17 | 0.847 |

Pitch-shift augmentation (random ±2 mel-bin shift of the whole spectrogram,
train only) **hurt dev mAP** in both lr settings. Plausible reason: a mel-bin
shift isn't a real pitch shift (harmonic spacing changes with pitch, the mel
scale is nonlinear), so it may blur the timbre cues it's meant to protect.

**Held-out result (26 eval instruments, chosen config):**

| Method | mAP | P@1 | P@5 | P@10 | R@10 |
|---|---|---|---|---|---|
| **Classifier CNN** (lr 1e-3, no shift, seed 1337) | **0.652** | **0.969** | **0.952** | **0.932** | **0.124** |
| MFCC mean+std kNN (fixed) | 0.346 | 0.902 | 0.772 | 0.670 | 0.092 |
| Audio-word skip-gram (fixed, retrained) | 0.200 | 0.550 | 0.391 | 0.325 | 0.044 |

R@10 ceiling (a perfect ranking) is **0.1376** on these 26 instruments and
0.1314 on all 53, so the CNN's 0.124 is close to the ceiling. Random-ranking mAP
is about 0.043 (26 instruments) and 0.021 (53).

**Seed check** (same chosen config, seeds 1337 / 1 / 2): held-out mAP
0.652 / 0.660 / 0.649 (mean 0.654), P@1 0.969 / 0.972 / 0.974. Stable.

**Disclosure for the report:** the script scores the held-out set at the end of
every run, so held-out numbers exist for the non-chosen configs too
(0.635, 0.647, 0.624). They were not used for selection. Selection used dev mAP
only, and the chosen config is also not the best held-out one among seeds.
