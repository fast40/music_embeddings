# final.tex reproduction bundle

Standalone, self-contained copy of the CSCI 467 final report. Nothing outside
this directory is needed to build it.

## Build

```sh
cd final-latex-reproduction
tectonic final.tex
```

- `tectonic` (no TeX Live install needed) both runs the BibTeX pass and the
  `xdvipdfmx` conversion. `final.pdf` is written next to `final.tex`.
- A first run needs network access: tectonic downloads the TeX bundle
  (packages used: `microtype`, `graphicx`, `booktabs`, `hyperref`, `times`,
  `fancyhdr`, `color`, `natbib`, `eso-pic`, `forloop`). Later runs are cached.
- Write output elsewhere with `tectonic --outdir out final.tex`.
- Do **not** need the original `-Z search-path=..` flag used in `shared/`;
  every file the document pulls in is local to this directory.

Expected result: 454,237-byte `final.pdf` (identical to `shared/final.pdf`),
with only cosmetic underfull/overfull box warnings.

## Contents

```
final.tex                              document
icml2021.sty  icml2021.bst             course template
algorithm.sty algorithmic.sty          required by icml2021.sty (old versions
                                       not in current TeX Live)
main.bib                               12 entries, 6 actually cited:
                                       engel2017nsynth, khosla2020supervised,
                                       mikolov2013word2vec, kim2023instruments,
                                       levaillant2025timbre, lostanlen2021scattering

final-results/stage1/assets/dev.tex        Table: temperature comparison
final-results/stage1/assets/held-out.tex   Table: primary held-out results
final-results/stage1/assets/families.tex   Table: per-family P@1
final-results/stage1/assets/example.png    Figure: string confusion example
final-results/stage2/assets/dev.tex        Table: scale-up temperature
final-results/stage2/assets/held-out.tex   Table: scale-up results
final-results/followup/scaling.tex         Table: training-pool comparison
```

`README.md` is the only file not consumed by LaTeX. `final-results/` paths are
referenced from `final.tex` via the `\primaryassets`, `\scaleassets`, and
`\followupassets` macros; keep that layout if editing.

## Where things came from

Copied from `../shared/` (document + `final-results/`) and `..` (template,
styles, bibliography). To refresh after editing the source report, re-copy
`shared/final.tex` and the `final-results/` assets listed above.
