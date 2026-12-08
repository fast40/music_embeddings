# Error analysis: `runs/baselines/audioword_26/test_embeddings.pt`

1921 queries, 26 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| bass | 426 | 0.638 |
| keyboard | 376 | 0.572 |
| guitar | 350 | 0.340 |
| organ | 254 | 0.504 |
| string | 151 | 0.411 |
| reed | 130 | 0.715 |
| brass | 114 | 0.728 |
| flute | 55 | 0.782 |
| mallet | 43 | 0.721 |
| vocal | 22 | 0.500 |
| **all** | 1921 | 0.550 |

## What the wrong top-1 neighbors look like

- wrong top-1: 864 of 1921 queries
- same family as the query: 190/864 (22%)
- same source (acoustic/electronic/synthetic): 361/864 (42%)
- exact same pitch: wrong top-1 158/864 (18%) vs correct top-1 423/1057 (40%)
- mean |pitch difference| to top-1: wrong 17.9 vs correct 6.2 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| guitar_acoustic_010 | keyboard_synthetic_000 | 27 |
| string_acoustic_012 | string_acoustic_071 | 26 |
| string_acoustic_071 | string_acoustic_012 | 26 |
| bass_electronic_025 | keyboard_synthetic_000 | 16 |
| string_acoustic_056 | keyboard_synthetic_000 | 15 |
| bass_synthetic_135 | guitar_acoustic_010 | 14 |
| guitar_electronic_028 | string_acoustic_056 | 13 |
| bass_electronic_025 | string_acoustic_056 | 12 |
| bass_synthetic_098 | keyboard_synthetic_000 | 12 |
| bass_synthetic_135 | keyboard_synthetic_000 | 12 |

## 8 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| bass_synthetic_034-021-075 | keyboard_electronic_001-047-127 ✗ | string_acoustic_071-028-127 ✗ | bass_synthetic_034-023-075 ✓ |
| guitar_acoustic_010-093-127 | bass_electronic_025-055-025 ✗ | guitar_acoustic_010-103-050 ✓ | guitar_acoustic_010-098-100 ✓ |
| guitar_electronic_028-070-127 | guitar_acoustic_030-043-075 ✗ | guitar_acoustic_015-057-100 ✗ | guitar_electronic_028-072-025 ✓ |
| guitar_electronic_028-092-127 | string_acoustic_056-079-050 ✗ | keyboard_synthetic_000-032-127 ✗ | guitar_electronic_028-077-050 ✓ |
| keyboard_electronic_001-024-075 | guitar_acoustic_015-042-025 ✗ | guitar_acoustic_015-033-075 ✗ | guitar_acoustic_015-034-075 ✗ |
| keyboard_electronic_003-058-100 | reed_acoustic_023-079-100 ✗ | guitar_acoustic_010-028-025 ✗ | bass_electronic_025-063-100 ✗ |
| keyboard_electronic_003-090-100 | guitar_acoustic_010-090-025 ✗ | keyboard_synthetic_000-072-127 ✗ | bass_synthetic_098-023-100 ✗ |
| string_acoustic_012-041-025 | string_acoustic_071-041-025 ✗ | string_acoustic_012-033-075 ✓ | string_acoustic_071-041-050 ✗ |

## Pitch robustness (gallery = only clips at a different pitch than the query)

- queries with a different-pitch positive: 1921
- mAP 0.197, P@1 0.465
