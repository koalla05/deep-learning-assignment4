# Training result snapshots

We keep compact, checksum-verified exports from completed training runs here. They support
the reported results, not complete inference bundles. Weights and recovery state remain on Drive.

The latest [submission results](2026-11-29/README.md) include actual Kaggle
receipts, prediction hashes and comparisons with the earlier solo checkpoints.
The uploaded CSVs are also collected in [submissions/](../../submissions/README.md).

## What to bring from Drive

For each completed run, we copied these files from `runs/<run-name>/` to
`transformers/results/<date>/runs/<run-name>/`:

- `config.json`, `provenance.json`: exact recipe, source/input hashes and package versions.
- `metrics.json`, `history.json`, `grad_flow.json`: final scores and training curves.
- `decoding.json`, `submission.csv`: decoding settings and the exact exported predictions.
- `wandb.json`: the run ID and dashboard URL; never copy credentials.
- `kaggle/*.json`, when available: actual leaderboard results and prediction hashes.
- The original `complete.json`, renamed `source-complete.json` in the snapshot.

Verify each copied file against its SHA-256 in the original completion manifest. That manifest also
lists large files deliberately omitted here; its presence does not make a Git snapshot loadable as a
full model. Do not pass this snapshot directory to `run_or_load` or `predict_saved`.

Keep model/tokenizer directories, the full `probs.pkl` and `rows.json`, `work/`, optimizer checkpoints,
raw logs, source archives and W&B transaction directories on Drive. For ensembling the existing test
and gold posts, commit the compact `ensemble/` extracts described in the
[dated results guide](2026-11-28/README.md). These retain target-post probabilities, text identities
and token offsets without duplicating the large sentence-validation outputs.
Do not copy OAuth tokens, API keys, `.netrc`, or credential files.

For a completed notebook, its small LR comparison, selection and CV tables can also be committed.
Export figures selectively when they explain a finding. Copy a notebook back only after execution has
finished and its outputs have been inspected; do not replace an actively edited notebook with a stale
Drive copy. An unfinished run's checkpoints belong on Drive, not in the results snapshot.

## Current Drive locations

The immutable backup is `MyDrive/dl-a4-ner-migrated-20261128/` and the
active output is `MyDrive/dl-a4-ner-training-20261128/`. mBERT's completed runs are in the backup;
mDeBERTa and XLM-R runs are in the active output. Kaggle receipts and human-readable submission files
are in the active output's `kaggle-submissions/20261128-solo/` directory.

The `2026-11-28/` snapshot was collected using file reads without interrupting training. Only completed
runs are included. See [summary.csv](2026-11-28/summary.csv) for a compact comparison.
XLM-R fold2 did not finish. Teacher-label development scores and actual Kaggle public
scores have separate columns.
`train_minutes` is copied from each run's saved metrics. For resumed runs it can describe only the
last invocation, so it should not be used to compare total model training costs across architectures.
