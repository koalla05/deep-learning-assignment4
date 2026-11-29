# Fold averages and final ensembles — 29 November 2026

We submitted fixed equal-weight three-fold averages to
[KSE UA Location Extraction 2026](https://www.kaggle.com/competitions/kse-ua-location-extraction-2026/submissions).
These are separate within-family probability ensembles, not a mixed-model ensemble.

| Model | Folds | LR | Public F1 | Solo fold-0 F1 | Difference | Submission |
| --- | --- | --- | ---: | ---: | ---: | --- |
| mBERT cased | 0/1/2 | `5e-5` | 0.65367 | 0.63436 | +0.01931 | 59108413 |
| mDeBERTa v3 base | 0/1/2 | `3e-5` | 0.62908 | 0.63609 | -0.00701 | 59108416 |

mBERT improved on its solo checkpoint; mDeBERTa did not. Solo XLM-R large was
strongest at this stage, with 0.65568. We did not retune either CV3 candidate.

## Later ensembles

We then averaged three completed XLM-R runs: LR `1e-5` folds 0 and 1, plus
LR `2e-5` fold 0. This is a three-run average, not selected-LR CV3.
Character alignment allowed us to combine that average with the other tokenizers.

| Candidate | Submission ID | Public F1 | Delta vs XLM-R avg3 (0.65960) |
| --- | --- | ---: | ---: |
| `xlmr3_avg3` | 59110528 | 0.65960 | — |
| `blend3fix_char` | 59112545 | 0.64856 | -0.01104 |
| `xlmr3t06_t06` | 59112770 | 0.65950 | -0.00010 |
| `avg3snap_snapfix` | 59114543 | 0.66767 | +0.00807 |
| `xlmr75mbert25_snap` | 59116040 | 0.66768 | +0.00808 |

The three-family blend uses equal weights for XLM-R avg3, mBERT CV3 and mDeBERTa
CV3, threshold `0.5`, token aggregation and BIO merging. We used token aggregation
because mean aggregation grouped words with attached punctuation and dropped places.
The `0.6` threshold probe changed 26/477 posts but gave no improvement.
Whole-word snapping corrected fragments such as «нецьк» to «Донецьк» and changed
16/477 posts. The final 0.75 XLM-R / 0.25 mBERT blend followed by snapping changed
15/477 posts relative to snapfix and improved public F1 by only +0.00001.

These local scores use teacher labels for Half A/B; Gold26 is report-only:

| Candidate | Half A F1 | Half B F1 | Gold26 F1 | Entities | Empty rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| `xlmr3_avg3` | 0.92688971 | 0.89456869 | 0.84210526 | 717 | 164 |
| `blend3fix_char` | 0.92137592 | 0.89556962 | 0.81578947 | — | — |
| `xlmr3t06_t06` | 0.91959799 | 0.88745981 | 0.83783784 | 702 | 166 |
| `avg3snap_snapfix` | 0.93664596 | 0.89920000 | 0.84210526 | 714 | 164 |
| `xlmr75mbert25_snap` | 0.93516209 | 0.90560000 | 0.83116883 | 711 | 162 |

We selected `xlmr75mbert25_snap` and `avg3snap_snapfix` as our final submissions.
Their exact uploaded CSVs, IDs, scores and regeneration entry points are in
[submissions/](../../../submissions/README.md).

## CV3 provenance and reproduction

The [summary](summary.csv) and `ensembles/<model>-cv3/` preserve each CSV,
actual Kaggle receipt, metrics and original candidate manifest. The source members are:

- mBERT: `05-mbert-81e05d78d61e-lr5e-05-fold{0,1,2}`.
- mDeBERTa: `04-mdeberta-2b09eaff5a62-lr3e-05-fold{0,1,2}`.

We checked all six compact snapshots against source manifests, probability checksums, text,
row, label, normalization and token-offset checks. Equal probability averages
were decoded once with threshold `0.5`, token aggregation and BIO merging.
Each CSV contains all 477 official IDs in order and only exact-substring locations.

mBERT reproduced the earlier saved ensemble probabilities and CSV byte-for-byte.
mDeBERTa reproduced the earlier saved ensemble metrics.

| Model | Half A F1 | Half B F1 | Gold26 F1 | CSV SHA-256 |
| --- | ---: | ---: | ---: | --- |
| mBERT | 0.89049338 | 0.89968652 | 0.81578947 | `55d44b4f5a9dfe0b466ee63b4a8a06dd2f122ad1f6786f44aad8211b4299f5ac` |
| mDeBERTa | 0.90447400 | 0.86461538 | 0.81578947 | `0c5b1d2f2d157dbf657ee34a1a8f348365e1c7d63319ff19987ed1d3277ac5e3` |

Half B has teacher pseudo-labels and has been used for development; Gold26 is
report-only. These local scores are not the public leaderboard score.

Use [`07_cv3_submissions.ipynb`](../../07_cv3_submissions.ipynb) to reproduce.
Its default is prepare-only. Original candidates, averaged arrays, official-text
verification copies, upload intents, receipts and executed preparation notebooks
remain under ignored `transformers/artifacts/cv3-submissions/`. The tracked
directories are compact evidence, not complete candidate directories:
`candidate.json` references the original filenames and omitted `averaged.npz`.
No model weights were downloaded and no training sources were changed.

Selected-LR XLM-R CV3 remains unavailable: its completed fold-1 snapshot is local and
verified, but fold 2 is incomplete. The notebook rejects missing members instead
of submitting a partial average. See [recovery notes](../../recovery/README.md).
