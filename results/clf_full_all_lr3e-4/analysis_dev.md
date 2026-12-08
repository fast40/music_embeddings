# Error analysis: `runs/clf_full_all_lr3e-4/dev_embeddings.pt`

2280 queries, 114 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| organ | 440 | 0.939 |
| bass | 300 | 0.997 |
| string | 300 | 0.933 |
| mallet | 260 | 0.996 |
| guitar | 240 | 1.000 |
| keyboard | 220 | 0.991 |
| reed | 160 | 0.944 |
| brass | 140 | 1.000 |
| vocal | 140 | 0.993 |
| flute | 40 | 1.000 |
| synth_lead | 40 | 1.000 |
| **all** | 2280 | 0.973 |

## What the wrong top-1 neighbors look like

- wrong top-1: 61 of 2280 queries
- same family as the query: 54/61 (89%)
- same source (acoustic/electronic/synthetic): 57/61 (93%)
- exact same pitch: wrong top-1 23/61 (38%) vs correct top-1 382/2219 (17%)
- mean |pitch difference| to top-1: wrong 2.6 vs correct 3.7 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| string_acoustic_073 | string_acoustic_016 | 9 |
| organ_electronic_016 | organ_electronic_006 | 5 |
| organ_electronic_075 | organ_electronic_016 | 5 |
| string_acoustic_016 | string_acoustic_073 | 5 |
| organ_electronic_006 | organ_electronic_016 | 4 |
| organ_electronic_016 | organ_electronic_075 | 4 |
| reed_acoustic_005 | reed_acoustic_012 | 4 |
| reed_acoustic_012 | reed_acoustic_005 | 4 |
| organ_electronic_036 | organ_electronic_099 | 3 |
| string_acoustic_016 | string_acoustic_037 | 3 |

## 10 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| keyboard_electronic_065-031-025 | mallet_acoustic_069-027-050 ✗ | keyboard_electronic_065-108-075 ✓ | keyboard_electronic_065-024-075 ✓ |
| organ_electronic_016-083-127 | organ_electronic_006-083-100 ✗ | organ_electronic_016-082-075 ✓ | organ_electronic_075-083-127 ✗ |
| organ_electronic_075-037-050 | organ_electronic_016-036-127 ✗ | organ_electronic_075-035-075 ✓ | organ_electronic_075-035-100 ✓ |
| organ_electronic_075-042-100 | organ_electronic_016-042-050 ✗ | organ_electronic_016-042-127 ✗ | organ_electronic_016-044-050 ✗ |
| organ_electronic_075-070-127 | organ_electronic_016-070-075 ✗ | organ_electronic_075-066-100 ✓ | organ_electronic_006-073-025 ✗ |
| reed_acoustic_005-035-127 | reed_acoustic_012-032-127 ✗ | reed_acoustic_005-022-127 ✓ | reed_acoustic_005-046-127 ✓ |
| reed_acoustic_005-046-127 | reed_acoustic_012-046-127 ✗ | reed_acoustic_005-053-127 ✓ | reed_acoustic_005-045-127 ✓ |
| string_acoustic_017-057-100 | string_acoustic_049-059-075 ✗ | string_acoustic_049-056-050 ✗ | string_acoustic_049-055-075 ✗ |
| string_acoustic_073-038-025 | string_acoustic_016-038-100 ✗ | string_acoustic_016-038-127 ✗ | string_acoustic_073-040-050 ✓ |
| string_acoustic_073-041-075 | string_acoustic_016-046-050 ✗ | string_acoustic_073-040-050 ✓ | string_acoustic_073-038-025 ✓ |

## Pitch robustness (gallery = only clips at a different pitch than the query)

- queries with a different-pitch positive: 2280
- mAP 0.813, P@1 0.970
