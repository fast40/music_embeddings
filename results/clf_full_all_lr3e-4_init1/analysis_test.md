# Error analysis: `runs/clf_full_all_lr3e-4_init1/test_embeddings.pt`

4096 queries, 53 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| bass | 843 | 0.998 |
| keyboard | 766 | 1.000 |
| guitar | 652 | 0.998 |
| organ | 502 | 1.000 |
| string | 306 | 0.814 |
| brass | 269 | 1.000 |
| reed | 235 | 1.000 |
| mallet | 202 | 1.000 |
| flute | 180 | 1.000 |
| vocal | 141 | 1.000 |
| **all** | 4096 | 0.985 |

## What the wrong top-1 neighbors look like

- wrong top-1: 60 of 4096 queries
- same family as the query: 59/60 (98%)
- same source (acoustic/electronic/synthetic): 59/60 (98%)
- exact same pitch: wrong top-1 36/60 (60%) vs correct top-1 1196/4036 (30%)
- mean |pitch difference| to top-1: wrong 1.0 vs correct 2.0 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| string_acoustic_012 | string_acoustic_071 | 24 |
| string_acoustic_071 | string_acoustic_012 | 20 |
| string_acoustic_080 | string_acoustic_071 | 6 |
| string_acoustic_080 | string_acoustic_012 | 4 |
| string_acoustic_071 | string_acoustic_080 | 3 |
| bass_electronic_025 | bass_electronic_027 | 1 |
| bass_electronic_027 | bass_electronic_025 | 1 |
| guitar_acoustic_030 | bass_synthetic_134 | 1 |

## 8 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| guitar_acoustic_030-021-127 | bass_synthetic_134-023-025 ✗ | bass_synthetic_134-034-075 ✗ | bass_synthetic_134-023-075 ✗ |
| string_acoustic_012-040-127 | string_acoustic_071-040-100 ✗ | string_acoustic_012-040-100 ✓ | string_acoustic_012-040-050 ✓ |
| string_acoustic_012-053-025 | string_acoustic_071-050-050 ✗ | string_acoustic_012-054-050 ✓ | string_acoustic_071-053-075 ✗ |
| string_acoustic_012-055-050 | string_acoustic_071-055-050 ✗ | string_acoustic_071-054-075 ✗ | string_acoustic_012-054-050 ✓ |
| string_acoustic_071-030-100 | string_acoustic_012-030-127 ✗ | string_acoustic_071-029-100 ✓ | string_acoustic_012-028-075 ✗ |
| string_acoustic_071-054-075 | string_acoustic_012-055-050 ✗ | string_acoustic_071-055-050 ✓ | string_acoustic_012-054-050 ✗ |
| string_acoustic_080-037-127 | string_acoustic_012-039-127 ✗ | string_acoustic_080-024-100 ✓ | string_acoustic_080-041-127 ✓ |
| string_acoustic_080-042-075 | string_acoustic_012-042-025 ✗ | string_acoustic_080-041-025 ✓ | string_acoustic_012-042-050 ✗ |

## Pitch robustness (gallery = only clips at a different pitch than the query)

- queries with a different-pitch positive: 4096
- mAP 0.827, P@1 0.988
