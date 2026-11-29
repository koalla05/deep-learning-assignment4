# CV3 submissions - 29 November 2026

Both fixed equal-weight three-fold submissions completed in
[KSE UA Location Extraction 2026](https://www.kaggle.com/competitions/kse-ua-location-extraction-2026/submissions).
These are separate within-family probability ensembles, not a mixed-model ensemble.

| Model | Folds | LR | Public F1 | Solo fold-0 F1 | Difference | Submission |
| --- | --- | --- | ---: | ---: | ---: | --- |
| mBERT cased | 0/1/2 | `5e-5` | **0.65367** | 0.63436 | +0.01931 | 59108413 |
| mDeBERTa v3 base | 0/1/2 | `3e-5` | **0.62908** | 0.63609 | -0.00701 | 59108416 |

mBERT improved on its solo checkpoint; mDeBERTa did not. Solo XLM-R large remains
the strongest of these submissions at **0.65568**. No thresholds, weights or
membership were adjusted after observing these results.

## Provenance and reproduction

### Approved three-family character blend

On 29 November at 18:25 local, the explicitly approved `blend3fix_char` candidate
was uploaded exactly once through `ensembling.kaggle.submit`, then refreshed to
completed status.

| Candidate | Submission ID | Public F1 | Delta vs XLM-R avg3 (0.65960) |
| --- | --- | ---: | ---: |
| `blend3fix_char` | 59112545 | 0.64856 | -0.01104 |

The fixed equal-weight members are XLM-R avg3, mBERT CV3 and mDeBERTa CV3;
decoding uses threshold `0.5`, token aggregation and BIO merging.
The verified 477-row CSV SHA-256 is
`5fddf6fea19335111f8d3ce474d1f1c34ab1fc9370e3e01d3ddd34d13532fe95`.
Its candidate and durable receipt remain under
`transformers/artifacts/cv3-submissions/blend3fix_char/`.
Three submissions remain after this upload; XLM-R avg3 remains best.

The [summary](summary.csv) and `ensembles/<model>-cv3/` preserve each CSV,
actual Kaggle receipt, metrics and original candidate manifest. The source members are:

- mBERT: `05-mbert-81e05d78d61e-lr5e-05-fold{0,1,2}`.
- mDeBERTa: `04-mdeberta-2b09eaff5a62-lr3e-05-fold{0,1,2}`.

All six compact snapshots passed source-manifest, probability checksum, text,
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

XLM-R CV3 remains unavailable: its completed fold-1 snapshot is now local and
verified, but fold 2 is incomplete. The notebook rejects missing members instead
of submitting a partial average. See the [current Copilot handoff](../../../docs/COPILOT_HANDOFF.md)
and [recovery preparation](../../recovery/README.md).
