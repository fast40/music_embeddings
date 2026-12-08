# Error analysis: `runs/clf_full_all_lr3e-4_seed1/test_embeddings.pt`

4096 queries, 53 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| bass | 843 | 0.995 |
| keyboard | 766 | 1.000 |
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

- wrong top-1: 47 of 4096 queries
- same family as the query: 45/47 (96%)
- same source (acoustic/electronic/synthetic): 45/47 (96%)
- exact same pitch: wrong top-1 34/47 (72%) vs correct top-1 1230/4049 (30%)
- mean |pitch difference| to top-1: wrong 1.5 vs correct 1.9 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| string_acoustic_012 | string_acoustic_071 | 25 |
| string_acoustic_071 | string_acoustic_012 | 15 |
| bass_electronic_025 | bass_electronic_027 | 2 |
| bass_electronic_018 | reed_acoustic_023 | 1 |
| bass_electronic_027 | bass_electronic_025 | 1 |
| guitar_acoustic_030 | bass_synthetic_134 | 1 |
| string_acoustic_071 | string_acoustic_080 | 1 |
| string_acoustic_080 | string_acoustic_071 | 1 |

## 8 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| bass_electronic_025-061-127 | bass_electronic_027-061-127 ✗ | bass_electronic_025-061-075 ✓ | bass_electronic_025-056-075 ✓ |
| string_acoustic_012-036-025 | string_acoustic_071-037-025 ✗ | string_acoustic_012-033-075 ✓ | string_acoustic_012-034-025 ✓ |
| string_acoustic_012-040-025 | string_acoustic_071-040-100 ✗ | string_acoustic_012-040-050 ✓ | string_acoustic_071-041-025 ✗ |
| string_acoustic_012-045-100 | string_acoustic_071-045-050 ✗ | string_acoustic_012-044-100 ✓ | string_acoustic_012-045-050 ✓ |
| string_acoustic_012-047-025 | string_acoustic_071-047-025 ✗ | string_acoustic_012-049-025 ✓ | string_acoustic_071-053-075 ✗ |
| string_acoustic_012-049-025 | string_acoustic_071-049-025 ✗ | string_acoustic_012-049-050 ✓ | string_acoustic_071-052-075 ✗ |
| string_acoustic_071-028-025 | string_acoustic_012-028-025 ✗ | string_acoustic_012-028-075 ✗ | string_acoustic_071-028-100 ✓ |
| string_acoustic_071-029-050 | string_acoustic_012-029-050 ✗ | string_acoustic_012-029-075 ✗ | string_acoustic_071-031-050 ✓ |

## Pitch robustness (gallery = only clips at a different pitch than the query)

- queries with a different-pitch positive: 4096
- mAP 0.803, P@1 0.991
