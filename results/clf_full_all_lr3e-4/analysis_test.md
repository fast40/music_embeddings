# Error analysis: `runs/clf_full_all_lr3e-4/test_embeddings.pt`

4096 queries, 53 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| bass | 843 | 0.998 |
| keyboard | 766 | 0.999 |
| guitar | 652 | 0.998 |
| organ | 502 | 1.000 |
| string | 306 | 0.863 |
| brass | 269 | 1.000 |
| reed | 235 | 1.000 |
| mallet | 202 | 1.000 |
| flute | 180 | 1.000 |
| vocal | 141 | 1.000 |
| **all** | 4096 | 0.989 |

## What the wrong top-1 neighbors look like

- wrong top-1: 46 of 4096 queries
- same family as the query: 44/46 (96%)
- same source (acoustic/electronic/synthetic): 45/46 (98%)
- exact same pitch: wrong top-1 33/46 (72%) vs correct top-1 1216/4050 (30%)
- mean |pitch difference| to top-1: wrong 0.7 vs correct 2.0 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| string_acoustic_071 | string_acoustic_012 | 20 |
| string_acoustic_012 | string_acoustic_071 | 18 |
| string_acoustic_071 | string_acoustic_080 | 2 |
| string_acoustic_080 | string_acoustic_071 | 2 |
| bass_electronic_025 | bass_electronic_027 | 1 |
| bass_electronic_027 | bass_electronic_025 | 1 |
| guitar_acoustic_030 | bass_synthetic_134 | 1 |
| keyboard_acoustic_004 | guitar_acoustic_030 | 1 |

## 8 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| guitar_acoustic_030-021-127 | bass_synthetic_134-030-025 ✗ | bass_synthetic_134-023-025 ✗ | bass_synthetic_134-041-050 ✗ |
| string_acoustic_012-044-025 | string_acoustic_071-044-050 ✗ | string_acoustic_080-042-075 ✗ | string_acoustic_080-036-050 ✗ |
| string_acoustic_012-047-025 | string_acoustic_071-047-025 ✗ | string_acoustic_080-047-050 ✗ | string_acoustic_012-049-025 ✓ |
| string_acoustic_071-027-127 | string_acoustic_012-026-025 ✗ | string_acoustic_071-028-127 ✓ | string_acoustic_012-027-025 ✗ |
| string_acoustic_071-028-025 | string_acoustic_012-028-025 ✗ | string_acoustic_071-028-100 ✓ | string_acoustic_012-028-075 ✗ |
| string_acoustic_071-029-050 | string_acoustic_012-029-050 ✗ | string_acoustic_012-029-075 ✗ | string_acoustic_071-028-100 ✓ |
| string_acoustic_071-040-100 | string_acoustic_012-040-050 ✗ | string_acoustic_012-040-127 ✗ | string_acoustic_012-040-100 ✗ |
| string_acoustic_071-041-025 | string_acoustic_012-041-025 ✗ | string_acoustic_071-041-100 ✓ | string_acoustic_012-043-127 ✗ |

## Pitch robustness (gallery = only clips at a different pitch than the query)

- queries with a different-pitch positive: 4096
- mAP 0.823, P@1 0.991
