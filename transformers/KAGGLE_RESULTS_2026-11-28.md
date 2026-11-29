# Solo Transformer submissions — 28 November 2026

## CV3 addition - 29 November 2026

The [fixed three-fold results](results/2026-11-29/README.md) are now submitted
separately from the solo checkpoints. mBERT CV3 scored **0.65367** (59108413),
up **0.01931** from its solo result. mDeBERTa CV3 scored **0.62908** (59108416),
down **0.00701**. Both completed; receipts and prediction checksums are preserved.
Solo XLM-R remains highest at **0.65568**. No post-result tuning was performed.

## XLM-R addition — 29 November 2026

The completed XLM-R large fold-0 checkpoint was submitted without resuming fold 2:
`03-xlmr-large-626046ae0a7c-lr1e-05-fold0`, LR `1e-5`, two sentence epochs plus four
synthetic epochs. Submission **59106075** completed with public F1 **0.65568**, compared with
**0.63609** for mDeBERTa and **0.63436** for mBERT. This is a single-checkpoint submission,
not an ensemble; the leaderboard comparison does not establish statistical significance.

The unchanged CSV matched its source manifest, contained all 477 official IDs in order, and
contained only exact-substring location predictions. Its SHA-256 is
`083fb5c665ff72c987942a8eca7191e1af4af5b63808756001ebbf876184e84d`.
The [score record](results/2026-11-28/runs/03-xlmr-large-626046ae0a7c-lr1e-05-fold0/kaggle/59106075-public.json)
and summary table preserve the result. The upload file, verification and CLI receipt are local in
the ignored `transformers/artifacts/kaggle-submissions-20261129/` directory; no new Drive copy
was made during submission.

## Earlier submissions — 28 November 2026

Both submissions completed successfully in
[KSE UA Location Extraction 2026](https://www.kaggle.com/competitions/kse-ua-location-extraction-2026/submissions).
Each uses predictions from one fine-tuned checkpoint. No fold averaging or model ensemble was submitted.

| Model | Source run | Public score | Submission ID |
| --- | --- | ---: | --- |
| mBERT cased | `05-mbert-81e05d78d61e-lr5e-05-fold0` | 0.63436 | 59057824 |
| mDeBERTa v3 base | `04-mdeberta-2b09eaff5a62-lr3e-05-fold0` | 0.63609 | 59057837 |

The learning rates were selected using the existing half-B development results before submission.
Both runs use fold 0, two sentence-training epochs and four post-training epochs. These scores are
actual Kaggle public leaderboard results; they are separate from the teacher-label and Gold26 F1 scores.
The small difference between the models should not be treated as evidence of a reliable advantage.

Before upload through the Kaggle CLI, each CSV and run config matched its completed bundle's SHA-256
manifest. Both files contain the official test set's 477 IDs in exactly the same order, with
`text_id,locations` columns and valid lists of location strings. The exported predictions were unchanged.

The local files are in the ignored directory `transformers/artifacts/kaggle-submissions-20261128/`:

- `mbert_single_fold0_20261128.csv`
- `mdeberta_v3_base_single_fold0_20261128.csv`
- `results.json`: source runs, submission IDs, scores and prediction hashes.
- `kaggle-receipts.csv`: CLI scoring receipts.
- `single-model-bundles/`: original configs, completion manifests and per-run Kaggle score records.

The submission files and records are also preserved on the secondary account's Drive under
`MyDrive/dl-a4-ner-training-20261128/kaggle-submissions/20261128-solo/`.
The original migrated bundles remain unchanged. Submission and preservation use the file API and
do not execute code in, restart or stop the active training kernel.
