# Error analysis: `runs/clf_mid_lr1e-3/test_embeddings.pt`

1921 queries, 26 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| bass | 426 | 0.998 |
| keyboard | 376 | 1.000 |
| guitar | 350 | 0.974 |
| organ | 254 | 0.996 |
| string | 151 | 0.695 |
| reed | 130 | 0.992 |
| brass | 114 | 1.000 |
| flute | 55 | 1.000 |
| mallet | 43 | 1.000 |
| vocal | 22 | 0.955 |
| **all** | 1921 | 0.969 |

## What the wrong top-1 neighbors look like

- wrong top-1: 59 of 1921 queries
- same family as the query: 46/59 (78%)
- same source (acoustic/electronic/synthetic): 50/59 (85%)
- exact same pitch: wrong top-1 30/59 (51%) vs correct top-1 488/1862 (26%)
- mean |pitch difference| to top-1: wrong 6.3 vs correct 2.5 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| string_acoustic_012 | string_acoustic_071 | 25 |
| string_acoustic_071 | string_acoustic_012 | 19 |
| guitar_acoustic_010 | guitar_electronic_028 | 2 |
| guitar_acoustic_030 | string_acoustic_056 | 2 |
| guitar_acoustic_030 | mallet_acoustic_056 | 2 |
| bass_electronic_025 | flute_acoustic_002 | 1 |
| guitar_acoustic_015 | string_acoustic_056 | 1 |
| guitar_acoustic_030 | bass_electronic_025 | 1 |
| guitar_acoustic_030 | bass_synthetic_034 | 1 |
| organ_electronic_028 | flute_acoustic_002 | 1 |

## 8 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| guitar_acoustic_010-098-100 | guitar_electronic_028-096-075 ✗ | guitar_acoustic_010-093-127 ✓ | guitar_electronic_028-096-025 ✗ |
| string_acoustic_012-030-127 | string_acoustic_071-030-100 ✗ | string_acoustic_071-040-100 ✗ | string_acoustic_071-041-050 ✗ |
| string_acoustic_012-041-025 | string_acoustic_071-041-025 ✗ | string_acoustic_071-041-100 ✗ | string_acoustic_071-039-100 ✗ |
| string_acoustic_012-042-050 | string_acoustic_071-041-025 ✗ | string_acoustic_012-041-025 ✓ | string_acoustic_071-041-100 ✗ |
| string_acoustic_012-048-100 | string_acoustic_071-050-050 ✗ | string_acoustic_012-046-100 ✓ | string_acoustic_012-049-050 ✓ |
| string_acoustic_012-049-025 | string_acoustic_071-049-025 ✗ | string_acoustic_012-049-050 ✓ | string_acoustic_071-053-075 ✗ |
| string_acoustic_071-040-100 | string_acoustic_012-040-127 ✗ | string_acoustic_012-040-100 ✗ | string_acoustic_012-038-127 ✗ |
| string_acoustic_071-047-025 | string_acoustic_012-047-025 ✗ | string_acoustic_012-044-100 ✗ | string_acoustic_012-046-100 ✗ |

## Pitch robustness (gallery = only clips at a different pitch than the query)

- queries with a different-pitch positive: 1921
- mAP 0.650, P@1 0.977
