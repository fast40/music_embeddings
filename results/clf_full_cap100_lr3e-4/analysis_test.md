# Error analysis: `runs/clf_full_cap100_lr3e-4/test_embeddings.pt`

4096 queries, 53 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| bass | 843 | 0.993 |
| keyboard | 766 | 0.999 |
| guitar | 652 | 0.997 |
| organ | 502 | 1.000 |
| string | 306 | 0.804 |
| brass | 269 | 1.000 |
| reed | 235 | 1.000 |
| mallet | 202 | 1.000 |
| flute | 180 | 1.000 |
| vocal | 141 | 1.000 |
| **all** | 4096 | 0.983 |

## What the wrong top-1 neighbors look like

- wrong top-1: 69 of 4096 queries
- same family as the query: 65/69 (94%)
- same source (acoustic/electronic/synthetic): 66/69 (96%)
- exact same pitch: wrong top-1 43/69 (62%) vs correct top-1 1215/4027 (30%)
- mean |pitch difference| to top-1: wrong 1.8 vs correct 2.0 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| string_acoustic_012 | string_acoustic_071 | 23 |
| string_acoustic_071 | string_acoustic_012 | 21 |
| string_acoustic_080 | string_acoustic_071 | 9 |
| bass_electronic_025 | bass_electronic_027 | 3 |
| string_acoustic_071 | string_acoustic_080 | 3 |
| bass_electronic_027 | bass_electronic_025 | 2 |
| string_acoustic_012 | string_acoustic_080 | 2 |
| string_acoustic_080 | string_acoustic_012 | 2 |
| bass_electronic_018 | reed_acoustic_023 | 1 |
| guitar_acoustic_030 | bass_synthetic_134 | 1 |

## 10 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| bass_electronic_027-061-127 | bass_electronic_025-061-127 ✗ | bass_electronic_027-062-075 ✓ | bass_electronic_027-048-075 ✓ |
| string_acoustic_012-035-127 | string_acoustic_071-035-100 ✗ | string_acoustic_071-035-050 ✗ | string_acoustic_071-041-025 ✗ |
| string_acoustic_012-055-050 | string_acoustic_071-055-050 ✗ | string_acoustic_012-054-050 ✓ | string_acoustic_071-054-075 ✗ |
| string_acoustic_071-044-050 | string_acoustic_012-044-025 ✗ | string_acoustic_071-044-075 ✓ | string_acoustic_071-041-100 ✓ |
| string_acoustic_071-044-127 | string_acoustic_080-044-127 ✗ | string_acoustic_012-044-025 ✗ | string_acoustic_080-035-127 ✗ |
| string_acoustic_071-045-050 | string_acoustic_012-045-050 ✗ | string_acoustic_071-046-025 ✓ | string_acoustic_071-041-100 ✓ |
| string_acoustic_071-047-025 | string_acoustic_012-047-025 ✗ | string_acoustic_080-048-025 ✗ | string_acoustic_012-049-025 ✗ |
| string_acoustic_080-024-100 | string_acoustic_071-025-100 ✗ | string_acoustic_080-025-100 ✓ | string_acoustic_012-026-025 ✗ |
| string_acoustic_080-037-127 | string_acoustic_012-042-025 ✗ | string_acoustic_080-025-100 ✓ | string_acoustic_080-041-127 ✓ |
| string_acoustic_080-048-025 | string_acoustic_071-047-025 ✗ | string_acoustic_012-047-025 ✗ | string_acoustic_080-047-100 ✓ |
