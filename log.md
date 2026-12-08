# Log: classifier-CNN pipeline (branch `classifier`)

Running record of everything needed to write the final report. Newest entries at
the bottom of each section. Times are PST, 2026-12-07.

## Headline results (summary; details and provenance below)

**Full protocol: all 53 NSynth test instruments, 4,096 queries, fixed evaluator.**
Classifier CNN trained on 839 NSynth *train* instruments; settings picked on 114
held-out train instruments (dev).

| Method | mAP | P@1 | P@5 | P@10 | R@10 |
|---|---|---|---|---|---|
| **Classifier CNN, all clips, chosen by dev** | **0.823** | **0.989** | **0.984** | **0.978** | **0.126** |
| ↳ same, other init seed (same split) | 0.827 | 0.985 | 0.983 | 0.977 | 0.126 |
| ↳ same, other split + init seed | 0.803 | 0.989 | 0.985 | 0.980 | 0.127 |
| Classifier CNN, ≤100 clips per instrument | 0.795 | 0.983 | 0.979 | 0.970 | 0.125 |
| MFCC mean+std kNN | 0.227 | 0.876 | 0.704 | 0.587 | 0.077 |
| *random ranking / perfect ranking* | *≈0.021* | | | | *ceiling 0.131* |

**Mid-point protocol: 26 eval instruments of the test split, 1,921 queries.**
Classifier trained on 22 instruments, dev 5.

| Method | mAP | P@1 | P@5 | P@10 | R@10 |
|---|---|---|---|---|---|
| **Classifier CNN** (3 init seeds: 0.652 / 0.660 / 0.649) | **0.652** | **0.969** | **0.952** | **0.932** | **0.124** |
| MFCC mean+std kNN | 0.346 | 0.902 | 0.772 | 0.670 | 0.092 |
| Audio-word skip-gram | 0.200 | 0.550 | 0.391 | 0.325 | 0.044 |
| *random / perfect* | *≈0.043* | | | | *ceiling 0.138* |

**Key findings for the discussion:**
1. The classifier CNN beats MFCC on both protocols, by far more in mAP than P@1
   (MFCC usually gets the single nearest clip right but ranks the rest badly).
2. More training *instruments* helps a lot: test mAP 0.465 / 0.615 / 0.710 /
   0.795 with 25 / 100 / 300 / 839 instruments (roughly linear in log #instruments,
   not saturated; `scaling.png`). More clips per instrument helps a bit more
   (dev 0.786 → 0.814; test 0.795 → 0.823).
3. Pitch-shift augmentation (±2 mel bins) hurt dev mAP on both protocols. Dropped.
4. Remaining CNN errors are almost all string_acoustic_012 ↔ 071 (↔ 080). At the
   same pitch, 012 and 071 differ by 1.15 dB/cell on average, less than the same
   instrument one semitone away (6–7 dB). Mostly near-duplicate instruments.
5. The CNN doesn't rely on same-pitch matches (removing same-pitch candidates
   leaves mAP unchanged). The audio-word method does (P@1 0.550 → 0.465).
6. CNN mistakes stay within the family (94–98% same family/source); MFCC mistakes
   cross families about half the time.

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

### Classifier CNN, full protocol (18:45–18:56, `clf_full_cap100_lr1e-3`)

**Data / split (verified counts from the run's `config.json`):**
- Spectrogram cache `train_cap100`: every NSynth **train** instrument with ≥10
  notes (all 953 qualify), at most **100 clips per instrument**, sampled with
  `random.Random(0)` → 92,737 clips.
- Dev = **114 instruments** (12% of 953, `random.Random(1337).sample` over sorted
  names), capped at **20 clips each → 2,280 clips**. Dev families: organ 22,
  bass 15, string 15, mallet 13, guitar 12, keyboard 11, reed 8, brass 7,
  vocal 7, flute 2, synth_lead 2.
- Train = the other **839 instruments, 81,538 clips** (classifier has 839 outputs).
- Test = **all 53 NSynth test instruments, 4,096 clips**. Asserted disjoint from
  train and dev in code (they come from different official splits anyway).
- Input standardization from training clips: mean −24.98 dB, std 20.44 dB.

**Training:** same model and settings as the mid-point-split run (lr 1e-3, no pitch
shift, batch 128, 30 epochs, OneCycle, AdamW wd 1e-4, dropout 0.2, seed 1337).
~21 s/epoch, **10.4 min total**. Train accuracy (839-way) 0.03 → 0.96. Dev mAP
0.344 (epoch 1) → peak **0.781 at epoch 25** (chosen checkpoint), flat ~0.775–0.781
from epoch 23 on.

**Held-out result, all 53 test instruments (4,096 queries, same queries/gallery
for both rows, fixed evaluator):**

| Method | mAP | P@1 | P@5 | P@10 | R@10 |
|---|---|---|---|---|---|
| **Classifier CNN** (839 train instruments) | **0.787** | **0.985** | **0.980** | **0.973** | **0.125** |
| MFCC mean+std kNN | 0.227 | 0.876 | 0.704 | 0.587 | 0.077 |

R@10 ceiling on 53 instruments is 0.1314; random mAP ≈ 0.021.

Compared with the mid-point-split CNN (22 train instruments, mAP 0.652 on 26
instruments): more training instruments helps a lot, but the two numbers are on
different query sets, so only compare each to its own MFCC row
(26: 0.652 vs 0.346; 53: 0.787 vs 0.227).

**Caveat for the report:** the 53 test instruments were never used to fit or tune
this model, but 27 of them were used to train/tune the mid-point-split
experiment earlier tonight (and the architecture/lr came from that experiment).
So they're unseen by this model, but not a pristine holdout for the project as
a whole.

### Error analysis, full-protocol CNN vs MFCC on 53 test instruments

Files: `results/clf_full_cap100_lr1e-3/analysis_test.md`,
`results/mfcc_53/analysis_test.md` (`scripts/analysis.py`).

P@1 by query family:

| family | queries | CNN | MFCC |
|---|---|---|---|
| bass | 843 | 0.996 | 0.879 |
| keyboard | 766 | 1.000 | 0.829 |
| guitar | 652 | 0.998 | 0.840 |
| organ | 502 | 1.000 | 0.926 |
| **string** | 306 | **0.817** | 0.801 |
| brass | 269 | 1.000 | 0.926 |
| reed | 235 | 1.000 | 0.940 |
| mallet | 202 | 1.000 | 0.886 |
| flute | 180 | 1.000 | 0.933 |
| vocal | 141 | 1.000 | 0.972 |
| all | 4096 | 0.985 | 0.876 |

Findings:
- **CNN errors are almost all one cluster:** 60 wrong top-1 of 4,096, and 56 of the
  60 are among three acoustic string instruments: string_acoustic_012 ↔ 071
  (26 + 21), plus 080 (4 + 2 + 2 + 1). These are the same pair the mid-point
  report showed in Figure 1 as having nearly identical spectrograms at the same
  pitch/velocity. Strings are the only family where the CNN barely beats MFCC
  (0.817 vs 0.801).
- **CNN mistakes stay "close":** 58/60 wrong neighbors are the same family and
  58/60 the same source (acoustic/electronic/synthetic). For MFCC only 47%
  same family / 49% same source, i.e. MFCC errors jump across families
  (e.g. flute_synthetic_000 → guitar_acoustic_010; reed_acoustic_011 →
  vocal_acoustic_000).
- **Pitch as a confounder:** when the CNN is wrong, the wrong neighbor has the
  exact same pitch 57% of the time, vs 28% for correct top-1 neighbors. So
  same-pitch notes of a similar instrument are what fool it. MFCC shows the
  same pattern more strongly (72% vs 46%), and MFCC's correct matches are also
  closer in pitch (1.2 vs 2.0 semitones for CNN), i.e. MFCC leans on pitch more.
- Concrete failure examples (random sample, seed 0): string_acoustic_012-045-050 →
  string_acoustic_071-045-050 (same pitch 45, same velocity 50); all top-3 wrong.
  string_acoustic_071-055-050 → string_acoustic_012-055-050 (same pitch and
  velocity), top-2 correct. bass_electronic_027-022-050 →
  bass_electronic_025-022-050 (same pitch/velocity), then two correct.
- MFCC has errors the CNN doesn't: keyboard_electronic_098 → bass_synthetic_068 /
  keyboard_electronic_002 (12 + 11), guitar_acoustic_010 → guitar_electronic_028 (18).

### Full-protocol dev experiments (18:56–19:17)

Same split as above (839 train / 114 dev / 53 test; train capped at 100
clips per instrument). Selection by **dev mAP only**.

| Run | lr | pitch shift | best epoch | **dev mAP** | final train acc | ~min |
|---|---|---|---|---|---|---|
| clf_full_cap100_lr1e-3 | 1e-3 | 0 | 25 | 0.781 | 0.961 | 10.4 |
| **clf_full_cap100_lr3e-4** | 3e-4 | 0 | 25 | **0.786** ← chosen | 0.945 | 10.5 |
| clf_full_cap100_lr1e-3_ps2 | 1e-3 | ±2 bins | 29 | 0.772 | 0.954 | 10.7 |

- Pitch shift hurt dev mAP again (0.772 vs 0.781 at the same lr), matching the
  mid-point-split result. Two protocols, same direction, so we drop it.
- lr 3e-4 vs 1e-3 differs by only 0.005 dev mAP; treat as roughly a tie that
  happens to favor 3e-4.
- Held-out scores of these runs (computed by the script, not used for selection):
  lr1e-3 0.787, **lr3e-4 0.795**, ps2 0.781 mAP; P@1 0.985 / 0.983 / 0.985.

**Chosen full-protocol model (by dev):** lr 3e-4, no pitch shift →
**53-instrument test mAP 0.795, P@1 0.983, P@5 0.979, P@10 0.970, R@10 0.125**
(vs MFCC 0.227 / 0.876 / 0.704 / 0.587 / 0.077).

### Next: train on ALL train-split clips (19:19 →)

`clf_full_all_lr3e-4`: chosen settings, but the training set is every clip of
the 839 train instruments (no 100-clip cap; cache `data/cache/train_all`,
289,205 clips over all 953 instruments). Dev = **exactly the same 2,280 dev
clips** as the capped runs (drawn from `runs/cache/train_cap100` via
`--dev-cache`), so its dev mAP is directly comparable to the table above.
Input mean/std now computed exactly in chunks (verified identical to the old
code on the mid-point split: −26.1699 / 20.2554).

### Error analysis of the chosen full-protocol model (`clf_full_cap100_lr3e-4`)

Files: `results/clf_full_cap100_lr3e-4/analysis_test.md` and `analysis_dev.md`.
Failed-query samples are random (`random.Random(0)`) among queries whose top-1
neighbor is a different instrument.

**Test (53 instruments):** 69 / 4,096 wrong top-1 (P@1 0.983). Same story as the
lr 1e-3 model: 60 of the 69 errors are among string_acoustic_012 / 071 / 080
(23 + 21 + 9 + 3 + 2 + 2). Strings P@1 0.804; every other family ≥ 0.993.
94% of wrong neighbors are the same family, 96% the same source. Wrong neighbor
has the exact same pitch 62% of the time vs 30% for correct neighbors.
Example: string_acoustic_071-047-025 → top-3 = string_acoustic_012-047-025,
string_acoustic_080-048-025, string_acoustic_012-049-025 (all wrong, all within
2 semitones and same velocity).

**Dev (114 train-split instruments, 2,280 queries):** 72 wrong top-1 (P@1 0.968).
The weak families on dev are organ (0.941), reed (0.931) and string (0.920).
Confusions are again between near-identical models of the same family:
string_acoustic_016 ↔ 073 (9 + 9), organ_electronic_075 ↔ 016 (6 + 5),
reed_acoustic_005 ↔ 012 (6 + 5). 82% of wrong neighbors are same family, 86%
same source; same pitch 36% (wrong) vs 17% (correct).
Example: string_acoustic_073-027-025 → string_acoustic_016-027-025 (same pitch
and velocity) then string_acoustic_016-027-075, the correct clip is only 3rd.

**Interpretation to write up:** the model has basically solved "which family /
which kind of instrument", and what's left is telling apart different
recordings/models of the same acoustic instrument (several acoustic string
"instruments" in NSynth are likely similar sampled cellos/violins/basses),
especially at the same pitch. Pitch is a partial confounder: same-pitch notes of
a sibling instrument are the main thing that beats a same-instrument note at a
different pitch.

### Figures (`scripts/figures.py`, committed in `results/figures/`)

- `dev_curves.png`: dev mAP per epoch for the three full-protocol dev runs. All
  plateau around epoch 20–25; pitch-shift (green) is noisier early and ends lowest.
- `failure_0.png`: chosen model, query string_acoustic_071-047-025. Top-1 is
  string_acoustic_012-047-025 (**cosine 0.999**, wrong); first correct clip is
  string_acoustic_071-049-025 at **rank 4** (cosine 0.982). Panels share one dB
  color scale.
- `failure_1.png`: query bass_electronic_027-061-127 → top-1
  bass_electronic_025-061-127 (wrong, same pitch and velocity).

**Measured near-duplicate evidence** (mean absolute log-mel difference per cell,
in dB, computed from the test cache):

| compared with query string_acoustic_071-047-025 | mean |Δ| dB |
|---|---|
| string_acoustic_012-047-025 (other instrument, **same** pitch/velocity) | **1.15** |
| string_acoustic_080-048-025 (other instrument, +1 semitone) | 6.03 |
| string_acoustic_071-049-025 (**same** instrument, +2 semitones) | 6.61 |
| string_acoustic_071-046-025 (**same** instrument, −1 semitone) | 7.28 |

Across all 12 pitch/velocity pairs that string_acoustic_012 and 071 share in
the test split, the mean difference is 3.16 dB. So at matching pitch these two
"instruments" are closer to each other than either is to itself one semitone
away. The CNN's main remaining error is mostly a property of the labels/data
(two near-identical sampled instruments), not something any timbre model
should be expected to separate. Same conclusion the mid-point reached from its
Figure 1, now with a number attached.

### Chosen settings on ALL train clips (19:18–19:50, `clf_full_all_lr3e-4`)

Same 839 train / 114 dev instruments as the capped runs, but **255,623 training
clips** (no per-instrument cap). Dev = the **identical 2,280 clips** used by the
capped runs, so dev mAP is directly comparable. lr 3e-4, 30 epochs, seed 1337.
~64 s/epoch, **32.1 min total**. Final train accuracy 0.966.

| Run | train clips | best epoch | **dev mAP** |
|---|---|---|---|
| clf_full_cap100_lr3e-4 | 81,538 | 25 | 0.786 |
| **clf_full_all_lr3e-4** | 255,623 | 26 | **0.814** ← new best |

Dev mAP climbs from 0.786 to 0.814 with ~3× the clips per instrument (same
instruments). Dev plateaus at 0.81 from epoch ~22 on.

**Held-out, all 53 test instruments (best-dev checkpoint):**

| Method | mAP | P@1 | P@5 | P@10 | R@10 |
|---|---|---|---|---|---|
| **Classifier CNN, all clips** | **0.823** | **0.989** | **0.984** | **0.978** | **0.126** |
| Classifier CNN, ≤100 clips/instrument | 0.795 | 0.983 | 0.979 | 0.970 | 0.125 |
| MFCC mean+std kNN | 0.227 | 0.876 | 0.704 | 0.587 | 0.077 |

Error analysis (`results/clf_full_all_lr3e-4/analysis_test.md`): 46 / 4,096 wrong
top-1. 42 of 46 are string_acoustic_012 ↔ 071 (20 + 18) and 071 ↔ 080 (2 + 2);
the other 4 are bass_electronic_025 ↔ 027 (1 + 1) and two singles. Strings P@1
0.863 (up from 0.804 with capped data); every other family ≥ 0.998. 96% of wrong
neighbors same family, 98% same source; wrong neighbors have the exact same
pitch 72% of the time (mean |Δpitch| 0.7 semitones) vs 30% for correct ones.

Dev analysis (`analysis_dev.md`): P@1 0.973 (61 wrong of 2,280). Weakest dev
families organ 0.939, string 0.933, reed 0.944. Confusions: string_acoustic_073
↔ 016 (9 + 5), organ_electronic 016/006/075 cluster (5 + 5 + 4 + 4),
reed_acoustic_005 ↔ 012 (4 + 4). Same pattern as test: sibling models of the
same acoustic/electronic instrument, usually at the same pitch.

### Pitch-robustness check (all methods)

`scripts/analysis.py` section 5: for each query, remove every candidate at the
**same pitch as the query** (this also removes same-instrument same-pitch clips
at other velocities), then rank the rest. If a method mostly finds positives by
matching pitch, this should hurt it.

| Method (protocol) | mAP normal → diff-pitch only | P@1 normal → diff-pitch only |
|---|---|---|
| Classifier CNN, all clips (53) | 0.823 → 0.823 | 0.989 → 0.991 |
| Classifier CNN, cap100 (53) | 0.795 → 0.795 | 0.983 → 0.986 |
| MFCC (53) | 0.227 → 0.225 | 0.876 → 0.885 |
| Classifier CNN, mid-point split (26) | 0.652 → 0.650 | 0.969 → 0.977 |
| MFCC (26) | 0.346 → 0.345 | 0.902 → 0.914 |
| Audio-word skip-gram (26) | 0.200 → 0.197 | **0.550 → 0.465** |

- The CNN doesn't need same-pitch matches: removing them leaves mAP unchanged and
  P@1 slightly *higher*, because the same-pitch sibling instruments that cause
  most of its errors are gone.
- The audio-word method loses 8.5 points of P@1. Its correct top-1 hits leaned
  on same-pitch clips. Makes sense: a 16×16 patch token encodes *where* energy is
  on the mel axis, so harmonics at a given pitch map to the same tokens.
- MFCC's P@1 also rises a bit, same reason as the CNN.

### Running: seed check of the all-clips run (19:51 →)

`clf_full_all_lr3e-4_seed1`: identical to `clf_full_all_lr3e-4` but seed 1.

### Repeat of the all-clips run with a different seed (19:51–20:23, `clf_full_all_lr3e-4_seed1`)

**Correction to the plan above:** in the full protocol, `--seed` also chose the dev
instruments (`random.Random(seed)`), so this was *not* a pure init-seed repeat.
It used a **different 114-instrument dev holdout** and therefore a slightly
different training set (839 instruments, 255,198 clips vs 255,623). Its dev mAP
(0.775 best, epoch 25) is on different dev instruments and **can't be compared**
with the 0.814 above. Its **test** score is on the same 53 instruments, so it
shows how much the final number moves when both the split and the init change:

| Run | split seed | init seed | test mAP | P@1 | P@5 | P@10 | R@10 |
|---|---|---|---|---|---|---|---|
| clf_full_all_lr3e-4 | 1337 | 1337 | 0.823 | 0.989 | 0.984 | 0.978 | 0.126 |
| clf_full_all_lr3e-4_seed1 | 1 | 1 | 0.803 | 0.989 | 0.985 | 0.980 | 0.127 |

So the headline mAP has roughly ±0.01 of run-to-run spread; P@1–P@10 barely
move. Report the chosen run (0.823) and mention the repeat (0.803), or report
the mean (0.813).

Fix (commit `a7402c4`): new `--split-seed` keeps the dev holdout fixed while
`--seed` changes only init/shuffling. The mid-point-protocol seed runs were
unaffected (that split has no randomness).

Running now (20:24 →): `clf_full_all_lr3e-4_init1` = split seed 1337 (same dev
clips as the chosen run), init seed 1. A pure init-seed repeat.

### Pure init-seed repeat (20:24–20:55, `clf_full_all_lr3e-4_init1`)

Same split as the chosen all-clips run (split seed 1337: same 839 train
instruments / 255,623 clips, same 2,280 dev clips), init/shuffle seed 1.
Best dev mAP **0.809** (epoch 19) vs 0.814 for seed 1337.

| Run | split seed | init seed | dev mAP | test mAP | P@1 | P@5 | P@10 | R@10 |
|---|---|---|---|---|---|---|---|---|
| clf_full_all_lr3e-4 (chosen) | 1337 | 1337 | 0.814 | 0.823 | 0.989 | 0.984 | 0.978 | 0.126 |
| clf_full_all_lr3e-4_init1 | 1337 | 1 | 0.809 | 0.827 | 0.985 | 0.983 | 0.977 | 0.126 |
| clf_full_all_lr3e-4_seed1 | 1 | 1 | (other dev set) | 0.803 | 0.989 | 0.985 | 0.980 | 0.127 |

- Init alone moves test mAP by ~0.004 (0.823 vs 0.827). Changing which 114
  instruments are held out for dev (and so which 839 are trained on) moves it
  more (0.803). Mean over the three: **0.818**; mean of the two same-split runs:
  **0.825**.
- init1's errors: 60 wrong top-1, again almost all string_acoustic_012/071/080
  (strings P@1 0.814). Pitch-robustness: mAP 0.827, P@1 0.988.

### Ablation: number of training instruments (20:57–21:02)

Same settings as `clf_full_cap100_lr3e-4` (lr 3e-4, ≤100 clips per instrument,
30 epochs, same 114 dev instruments / 2,280 dev clips, same 53 test
instruments), but training on a random subset of the 839 train instruments
(`--max-train-instruments`, subset drawn with `random.Random(1337)`). Checkpoint
chosen by dev mAP as always.

| train instruments | train clips | best epoch | dev mAP | test mAP | P@1 | P@5 | P@10 | R@10 | min |
|---|---|---|---|---|---|---|---|---|---|
| 25 | 2,488 | 22 | 0.430 | 0.465 | 0.951 | 0.908 | 0.860 | 0.110 | 0.4 |
| 100 | 9,762 | 25 | 0.599 | 0.615 | 0.975 | 0.955 | 0.936 | 0.120 | 1.4 |
| 300 | 29,210 | 23 | 0.706 | 0.710 | 0.982 | 0.969 | 0.956 | 0.123 | 3.8 |
| 839 | 81,538 | 25 | 0.786 | 0.795 | 0.983 | 0.979 | 0.970 | 0.125 | 10.5 |
| *MFCC (no training)* | | | | *0.227* | *0.876* | *0.704* | *0.587* | *0.077* | |

Figure: `results/figures/scaling.png` (dev and test mAP vs training instruments,
log x-axis, MFCC as a horizontal line).

- mAP grows roughly linearly in log(#training instruments) and hasn't flattened
  at 839, so more instruments would probably still help. NSynth train only has 953.
- Even 25 training instruments (2.5k clips, 26 s of training) beat MFCC on every
  metric (mAP 0.465 vs 0.227, P@1 0.951 vs 0.876).
- Dev and test track each other closely at every size, which supports using dev
  for selection.
- This also explains most of the gap between the mid-point-protocol CNN
  (22 instruments) and the full-protocol CNN (839).

### Which layer to use as the fingerprint (21:05, `scripts/layer_check.py`)

Post-hoc check on the chosen all-clips model, 53 test instruments. The layer was
fixed to the pooled features *before* any experiment; this only confirms that
choice, it wasn't used to select anything.

| fingerprint (L2-normalized, cosine) | dim | mAP | P@1 | P@5 | P@10 | R@10 |
|---|---|---|---|---|---|---|
| **pooled conv features** (used) | 256 | **0.823** | **0.989** | **0.984** | **0.978** | **0.126** |
| class scores (logits, pre-softmax) | 839 | 0.819 | 0.987 | 0.981 | 0.975 | 0.126 |
| softmax probabilities | 839 | 0.760 | 0.954 | 0.923 | 0.904 | 0.117 |

- The pooled layer is best, and the softmax layer is clearly worst: softmax pushes
  each clip toward "100% one training instrument", so two clips of an unseen
  instrument get matched only if they're squashed onto the same *training*
  instrument. The pooled features keep the full description of the sound.
- Logits are close to the pooled layer because they're just a linear map of it.
- (Pooled mAP here is 0.8235 vs 0.8233 in `metrics.json`: this script runs in
  fp32, training-time eval used bf16 autocast.)

### Model capacity: 2× wider CNN (21:04–21:29, `clf_full_cap100_lr3e-4_w2`)

Channels 64/128/256/512 (512-d fingerprint), 5.12M params vs 1.39M (both counts
include the 839-way head). Otherwise identical to `clf_full_cap100_lr3e-4`
(≤100 clips/instrument, lr 3e-4, same dev clips).

| Run | params | best epoch | dev mAP | test mAP | P@1 | min |
|---|---|---|---|---|---|---|
| clf_full_cap100_lr3e-4 (width 1) | 1.39M | 25 | 0.786 | 0.795 | 0.983 | 10.5 |
| clf_full_cap100_lr3e-4_w2 (width 2) | 5.12M | 30 | 0.794 | 0.796 | 0.985 | 26.0 |

- +0.008 dev mAP for 2.5× the training time, about the same size as the
  init-seed spread measured above (0.814 vs 0.809 = 0.005). Not a clear win.
- Dev was still creeping up at epoch 30 for width 2, so a longer run might add a
  little more.
- **Decision rule, set before any further runs:** a new configuration replaces
  the chosen model (`clf_full_all_lr3e-4`, dev 0.814) only if it beats it on dev
  by more than 0.01, i.e. clearly outside the observed seed noise.

### Running (21:31 →): wide model on all clips, `clf_full_all_lr3e-4_w2`

Width 2 + all 255,623 training clips, lr 3e-4, same dev clips. ~80 min expected.
Replaces the chosen model only if dev mAP > 0.824 (decision rule above).

README check (21:30): all 28 `uv run python ...` commands in the README parse
against their scripts' argument parsers (no typos in flags or paths).

### Result (22:52): wide model on all clips, `clf_full_all_lr3e-4_w2`

| Run | params | best epoch | dev mAP | test mAP | P@1 | min |
|---|---|---|---|---|---|---|
| clf_full_all_lr3e-4 (width 1, **chosen**) | 1.39M | — | 0.814 | 0.823 | 0.989 | — |
| clf_full_all_lr3e-4_w2 (width 2) | 5.12M | 20 | 0.814 | 0.833 | 0.990 | 82.2 |

- Dev mAP is a tie (0.8137 vs 0.814), so under the pre-set rule (must beat dev by
  >0.01) the chosen model stays `clf_full_all_lr3e-4`. Headline numbers unchanged.
- Its test mAP is 0.010 higher, but it was not selected on dev, so it must not be
  reported as the result. At most: "a 2x wider network tied on dev".
- Context (Kasra's report, same 53 test instruments): SupCon long run 0.859,
  his cross-entropy classifier 0.783.

Also at 22:09 someone ran `git checkout main` + `git pull` in the main repo folder
(not this pipeline; no commits to main). From 22:32 on, `classifier` commits are
made from a separate worktree, `~/github/music_embeddings_classifier`.

### Decision (23:15): classifier results are not in the submitted report

Eli and the report review decided not to add this pipeline to the final report:
the report already has a matched cross-entropy comparison (Kasra's, same encoder
and budget as SupCon: 0.783 vs 0.859), the page budget was full (6 body pages),
and adding it would have needed the code link to cover this branch. Everything
here stays on branch `classifier` for reference. Points that would be worth
using in any later write-up: the stronger independently tuned classifier (0.823
test mAP, still below SupCon's 0.859) and the training-instrument-count curve
(`results/figures/scaling.png`), which the report does not cover.

No further training runs are planned: nothing finishing after the 23:59
deadline can be used.
