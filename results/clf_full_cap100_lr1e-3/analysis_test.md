# Error analysis: `runs/clf_full_cap100_lr1e-3/test_embeddings.pt`

4096 queries, 53 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| bass | 843 | 0.996 |
| keyboard | 766 | 1.000 |
| guitar | 652 | 0.998 |
| organ | 502 | 1.000 |
| string | 306 | 0.817 |
| brass | 269 | 1.000 |
| reed | 235 | 1.000 |
| mallet | 202 | 1.000 |
| flute | 180 | 1.000 |
| vocal | 141 | 1.000 |
| **all** | 4096 | 0.985 |

## What the wrong top-1 neighbors look like

- wrong top-1: 60 of 4096 queries
- same family as the query: 58/60 (97%)
- same source (acoustic/electronic/synthetic): 58/60 (97%)
- exact same pitch: wrong top-1 34/60 (57%) vs correct top-1 1149/4036 (28%)
- mean |pitch difference| to top-1: wrong 1.8 vs correct 2.0 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| string_acoustic_012 | string_acoustic_071 | 26 |
| string_acoustic_071 | string_acoustic_012 | 21 |
| string_acoustic_080 | string_acoustic_071 | 4 |
| string_acoustic_012 | string_acoustic_080 | 2 |
| string_acoustic_071 | string_acoustic_080 | 2 |
| bass_electronic_018 | reed_acoustic_023 | 1 |
| bass_electronic_025 | bass_electronic_027 | 1 |
| bass_electronic_027 | bass_electronic_025 | 1 |
| guitar_acoustic_030 | bass_synthetic_134 | 1 |
| string_acoustic_080 | string_acoustic_012 | 1 |

## 8 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| bass_electronic_027-022-050 | bass_electronic_025-022-050 ✗ | bass_electronic_027-059-025 ✓ | bass_electronic_027-058-025 ✓ |
| string_acoustic_012-036-100 | string_acoustic_071-035-100 ✗ | string_acoustic_012-036-025 ✓ | string_acoustic_012-034-025 ✓ |
| string_acoustic_012-045-050 | string_acoustic_071-045-050 ✗ | string_acoustic_071-041-100 ✗ | string_acoustic_080-041-100 ✗ |
| string_acoustic_012-047-025 | string_acoustic_071-047-025 ✗ | string_acoustic_080-047-050 ✗ | string_acoustic_080-047-100 ✗ |
| string_acoustic_071-024-075 | string_acoustic_012-025-127 ✗ | string_acoustic_071-025-100 ✓ | string_acoustic_012-026-025 ✗ |
| string_acoustic_071-043-050 | string_acoustic_012-043-075 ✗ | string_acoustic_012-038-100 ✗ | string_acoustic_071-044-075 ✓ |
| string_acoustic_071-055-050 | string_acoustic_012-055-050 ✗ | string_acoustic_071-054-075 ✓ | string_acoustic_012-054-050 ✗ |
| string_acoustic_080-037-100 | string_acoustic_071-039-100 ✗ | string_acoustic_080-041-100 ✓ | string_acoustic_080-029-025 ✓ |
