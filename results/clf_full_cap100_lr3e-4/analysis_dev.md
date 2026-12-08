# Error analysis: `runs/clf_full_cap100_lr3e-4/dev_embeddings.pt`

2280 queries, 114 instruments.

## P@1 by query family

| family | queries | P@1 |
|---|---|---|
| organ | 440 | 0.941 |
| bass | 300 | 0.997 |
| string | 300 | 0.920 |
| mallet | 260 | 0.992 |
| guitar | 240 | 0.988 |
| keyboard | 220 | 0.982 |
| reed | 160 | 0.931 |
| brass | 140 | 1.000 |
| vocal | 140 | 0.993 |
| flute | 40 | 1.000 |
| synth_lead | 40 | 1.000 |
| **all** | 2280 | 0.968 |

## What the wrong top-1 neighbors look like

- wrong top-1: 72 of 2280 queries
- same family as the query: 59/72 (82%)
- same source (acoustic/electronic/synthetic): 62/72 (86%)
- exact same pitch: wrong top-1 26/72 (36%) vs correct top-1 375/2208 (17%)
- mean |pitch difference| to top-1: wrong 5.4 vs correct 3.7 semitones

## Top 10 confusions (query instrument → wrong top-1 instrument)

| query instrument | retrieved instead | count |
|---|---|---|
| string_acoustic_016 | string_acoustic_073 | 9 |
| string_acoustic_073 | string_acoustic_016 | 9 |
| organ_electronic_075 | organ_electronic_016 | 6 |
| reed_acoustic_005 | reed_acoustic_012 | 6 |
| organ_electronic_016 | organ_electronic_075 | 5 |
| reed_acoustic_012 | reed_acoustic_005 | 5 |
| organ_electronic_006 | organ_electronic_016 | 3 |
| organ_electronic_036 | organ_electronic_099 | 3 |
| string_acoustic_037 | string_acoustic_016 | 3 |
| keyboard_electronic_044 | keyboard_electronic_019 | 2 |

## 10 randomly sampled failed queries (seed 0)

| query note | top-1 | top-2 | top-3 |
|---|---|---|---|
| keyboard_electronic_044-044-127 | keyboard_electronic_019-052-127 ✗ | keyboard_electronic_044-051-100 ✓ | keyboard_electronic_044-046-100 ✓ |
| organ_electronic_036-065-100 | organ_electronic_099-065-025 ✗ | organ_electronic_036-067-100 ✓ | organ_electronic_099-066-075 ✗ |
| organ_electronic_091-086-050 | keyboard_synthetic_011-074-127 ✗ | organ_electronic_091-055-050 ✓ | keyboard_synthetic_011-093-127 ✗ |
| reed_acoustic_005-036-050 | reed_acoustic_012-035-025 ✗ | reed_acoustic_012-045-050 ✗ | reed_acoustic_005-047-025 ✓ |
| string_acoustic_016-027-075 | string_acoustic_073-027-025 ✗ | string_acoustic_073-026-075 ✗ | string_acoustic_016-027-025 ✓ |
| string_acoustic_016-035-075 | string_acoustic_037-024-127 ✗ | string_acoustic_037-035-127 ✗ | string_acoustic_073-027-025 ✗ |
| string_acoustic_016-045-025 | string_acoustic_073-045-075 ✗ | string_acoustic_016-052-075 ✓ | string_acoustic_073-038-025 ✗ |
| string_acoustic_037-052-075 | string_acoustic_016-048-025 ✗ | string_acoustic_016-052-075 ✗ | string_acoustic_037-050-075 ✓ |
| string_acoustic_073-024-025 | string_acoustic_016-027-075 ✗ | string_acoustic_016-027-025 ✗ | string_acoustic_073-027-025 ✓ |
| string_acoustic_073-027-025 | string_acoustic_016-027-025 ✗ | string_acoustic_016-027-075 ✗ | string_acoustic_073-026-100 ✓ |
