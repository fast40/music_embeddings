# Error analysis: `runs/baselines/mfcc_53/test_embeddings.pt`

4096 queries, 53 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| bass | 843 | 0.879 |
| keyboard | 766 | 0.829 |
| guitar | 652 | 0.840 |
| organ | 502 | 0.926 |
| string | 306 | 0.801 |
| brass | 269 | 0.926 |
| reed | 235 | 0.940 |
| mallet | 202 | 0.886 |
| flute | 180 | 0.933 |
| vocal | 141 | 0.972 |
| **all** | 4096 | 0.876 |

## What the wrong top-1 neighbors look like

- wrong top-1: 508 of 4096 queries
- same family as the query: 237/508 (47%)
- same source (acoustic/electronic/synthetic): 247/508 (49%)
- exact same pitch: wrong top-1 366/508 (72%) vs correct top-1 1654/3588 (46%)
- mean |pitch difference| to top-1: wrong 2.3 vs correct 1.2 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| string_acoustic_012 | string_acoustic_071 | 19 |
| string_acoustic_071 | string_acoustic_012 | 19 |
| guitar_acoustic_010 | guitar_electronic_028 | 18 |
| keyboard_electronic_098 | bass_synthetic_068 | 12 |
| keyboard_electronic_098 | keyboard_electronic_002 | 11 |
| bass_electronic_025 | bass_electronic_027 | 10 |
| string_acoustic_080 | string_acoustic_012 | 9 |
| bass_electronic_027 | bass_electronic_025 | 8 |
| bass_synthetic_068 | keyboard_electronic_002 | 8 |
| bass_synthetic_135 | guitar_electronic_028 | 8 |

## 8 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| bass_electronic_027-036-025 | bass_electronic_018-024-025 ✗ | bass_electronic_025-032-075 ✗ | bass_electronic_025-031-127 ✗ |
| flute_synthetic_000-106-100 | guitar_acoustic_010-094-127 ✗ | bass_synthetic_034-095-127 ✗ | bass_synthetic_034-095-100 ✗ |
| guitar_acoustic_030-048-050 | bass_synthetic_134-040-127 ✗ | bass_synthetic_134-047-100 ✗ | bass_electronic_018-050-075 ✗ |
| guitar_electronic_022-081-050 | keyboard_electronic_003-081-075 ✗ | guitar_electronic_022-082-127 ✓ | guitar_electronic_022-082-050 ✓ |
| mallet_acoustic_062-101-025 | keyboard_synthetic_000-102-025 ✗ | mallet_acoustic_062-106-025 ✓ | guitar_acoustic_021-102-025 ✗ |
| reed_acoustic_011-071-025 | vocal_acoustic_000-070-075 ✗ | reed_acoustic_011-072-127 ✓ | brass_acoustic_006-071-025 ✗ |
| string_acoustic_012-042-025 | string_acoustic_071-041-025 ✗ | string_acoustic_012-042-050 ✓ | string_acoustic_071-041-100 ✗ |
| string_acoustic_080-033-127 | string_acoustic_071-028-127 ✗ | keyboard_acoustic_004-041-127 ✗ | keyboard_acoustic_004-033-127 ✗ |

## Pitch robustness (gallery = only clips at a different pitch than the query)

- queries with a different-pitch positive: 4096
- mAP 0.225, P@1 0.885
