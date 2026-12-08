# Error analysis: `runs/baselines/mfcc_26/test_embeddings.pt`

1921 queries, 26 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| bass | 426 | 0.941 |
| keyboard | 376 | 0.915 |
| guitar | 350 | 0.843 |
| organ | 254 | 0.933 |
| string | 151 | 0.722 |
| reed | 130 | 0.954 |
| brass | 114 | 0.974 |
| flute | 55 | 0.964 |
| mallet | 43 | 0.860 |
| vocal | 22 | 1.000 |
| **all** | 1921 | 0.902 |

## What the wrong top-1 neighbors look like

- wrong top-1: 188 of 1921 queries
- same family as the query: 96/188 (51%)
- same source (acoustic/electronic/synthetic): 82/188 (44%)
- exact same pitch: wrong top-1 149/188 (79%) vs correct top-1 713/1733 (41%)
- mean |pitch difference| to top-1: wrong 2.3 vs correct 1.5 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| string_acoustic_012 | string_acoustic_071 | 20 |
| string_acoustic_071 | string_acoustic_012 | 20 |
| guitar_acoustic_010 | guitar_electronic_028 | 19 |
| keyboard_electronic_001 | keyboard_electronic_003 | 9 |
| bass_synthetic_135 | guitar_electronic_028 | 8 |
| guitar_electronic_028 | guitar_acoustic_010 | 8 |
| organ_electronic_028 | bass_synthetic_135 | 8 |
| organ_electronic_028 | guitar_acoustic_010 | 7 |
| bass_synthetic_034 | guitar_electronic_028 | 5 |
| guitar_acoustic_030 | guitar_electronic_028 | 5 |

## 8 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| bass_synthetic_034-105-127 | guitar_electronic_028-105-050 ✗ | guitar_acoustic_010-104-100 ✗ | bass_synthetic_034-104-127 ✓ |
| guitar_acoustic_030-077-100 | guitar_electronic_028-077-127 ✗ | guitar_electronic_028-077-050 ✗ | guitar_acoustic_030-076-100 ✓ |
| guitar_electronic_028-095-075 | guitar_acoustic_010-095-075 ✗ | bass_synthetic_135-095-100 ✗ | bass_synthetic_034-095-100 ✗ |
| keyboard_electronic_003-065-127 | keyboard_electronic_001-065-100 ✗ | guitar_acoustic_015-066-100 ✗ | keyboard_electronic_003-065-075 ✓ |
| keyboard_electronic_003-083-100 | bass_synthetic_135-083-127 ✗ | bass_synthetic_135-083-075 ✗ | guitar_electronic_028-082-127 ✗ |
| keyboard_electronic_078-082-100 | guitar_electronic_028-082-050 ✗ | keyboard_electronic_078-081-127 ✓ | guitar_electronic_028-082-100 ✗ |
| organ_electronic_028-050-127 | keyboard_electronic_001-041-075 ✗ | keyboard_electronic_001-037-075 ✗ | keyboard_electronic_001-047-075 ✗ |
| organ_electronic_028-090-025 | guitar_acoustic_010-090-075 ✗ | guitar_acoustic_010-090-025 ✗ | guitar_electronic_028-090-025 ✗ |

## Pitch robustness (gallery = only clips at a different pitch than the query)

- queries with a different-pitch positive: 1921
- mAP 0.345, P@1 0.914
