# Completed Transformer results

`summary.csv` indexes the completed runs, their metrics and their ensemble input paths. Actual Kaggle
scores have separate columns from local teacher-label scores. `STATUS.md` records the unfinished
queue at collection time; it is not a live training monitor.

29 November retrieval update: selected XLM-R **fold1** now has a verified compact
snapshot alongside fold0. Its 477 predictions and Half-A/B/Gold26 metrics reproduce
exactly; fold2 still has no final snapshot. See the
[retrieval and continuation preparation](../../recovery/README.md) and
[fresh verification evidence](../2026-11-29/recovery/fold1-verification.json).

## Preserved intermediate weights

At 22:53–22:56 UTC on 28 November, the active XLM-R fold-1 sentence-stage checkpoints at steps
**1,250** (epoch 0.947) and **1,500** (epoch 1.136) were copied outside the training directory's
checkpoint rotation. Their weights and JSON/tokenizer companions match the original completion
manifests and passed destination read-back SHA-256 verification. They occupy approximately 4.2 GiB
on Drive; no weights were downloaded to the laptop or committed to Git.

The copies are under
`MyDrive/dl-a4-ner-training-20261128/checkpoint-preservation/20261128T225335Z/`.
The immutable migration backup already retains mDeBERTa fold-1 sentence-stage checkpoints 1,750
and 2,000. The inventory also found final weights for ten distinct completed runs across the two
Drive roots; two completed runs exist in both roots.

See [checkpoint-preservation.json](checkpoint-preservation.json) for exact source/destination paths,
epochs and verification records. The new copies preserve models for evaluation/inference; optimizer
and RNG state were deliberately omitted. Original recovery checkpoints were left unchanged.
Run settings and provenance remain in the source run's `config.json` and `provenance.json`.

These are **sentence-stage** alternatives, not the synthetic-epoch-3 weights associated with the
earlier XLM-R validation peak. No verified intermediate synthetic-stage weights remained in the
completed trials' work directories. The copied models have not been evaluated or selected as replacements.
A separate file-only helper performed the copies and was shut down afterwards. The training kernel
remained busy, and its log was one second old at the final health check.

Each run has one directory:

```text
runs/<run-name>/
  config.json, provenance.json        recipe and source identity
  metrics.json, history.json          final scores and training curves
  grad_flow.json, wandb.json          gradient history and W&B link
  decoding.json, submission.csv      original decoding and predictions
  source-complete.json               original full Drive bundle manifest
  kaggle/                            actual submission receipt, if submitted
  ensemble/
    metadata.json                    texts, row IDs, labels, settings, hashes
    probabilities.npz                saved token offsets and probabilities
```

## Ensemble inputs

These are lossless extracts of the saved `probs.pkl` for `half_A`, `half_B` and `gold26` only.
Together Half A and Half B contain all 477 Kaggle test posts. Gold26 contains the 26 human-labeled
example posts. Full sentence/synthetic validation outputs and trained model weights remain on Drive.
The original probabilities were saved as float16 by training; extraction preserves that precision
and does not rerun inference or recompute predictions.

For each split, the NPZ has three ordinary NumPy arrays:

| Key | Meaning |
| --- | --- |
| `<split>_probs` | Concatenated token probabilities; columns follow `metadata["labels"]` |
| `<split>_offsets` | Matching token character offsets, `[start, end)` within each text |
| `<split>_indptr` | Start/end indices locating each text's tokens in the concatenated arrays |

The metadata keeps texts and row information in matching order. Half-A/B rows include `text_id`,
which should determine the final submission order. Its `source_sha256` values identify the original
Drive files; `probabilities_sha256` verifies the extracted NPZ. Source file hashes were checked
before extraction, and every saved array passed an exact round-trip comparison.
`ensemble-verification.json` records the subsequent checks for all ten runs: the extracted probabilities
reproduce every location list in each run's original 477-row submission CSV, with zero differing rows.
The later fold1 addition has its own verification record linked above; it was not
part of that original ten-run report.

Load a post's token probabilities without unpickling anything:

```python
import hashlib
import json
from pathlib import Path

import numpy as np

run = Path("transformers/results/2026-11-28/runs/<run-name>")
metadata = json.loads((run / "ensemble/metadata.json").read_text())
path = run / "ensemble/probabilities.npz"
assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["probabilities_sha256"]

split, post = "half_B", 0
with np.load(path, allow_pickle=False) as arrays:
    start, end = arrays[f"{split}_indptr"][post:post + 2]
    offsets = arrays[f"{split}_offsets"][start:end]
    probabilities = arrays[f"{split}_probs"][start:end]
text = metadata["sets"][split][post]
row = metadata["rows"][split][post]
```

Before averaging folds, check that text IDs, text hashes, label order and token offsets match.
Different architectures have different tokenizers: their array rows cannot be averaged directly.
Use character alignment or decoded-entity voting for cross-model ensembles. These extracts include
the offsets and texts needed to implement that alignment; they are not an automatic ensemble runner.
The current `ner.cv.fold_average` expects full original bundles and should not be pointed at these
partial snapshots.

## Extract another completed run

Use the shared exporter on a trusted local copy or a mounted Drive bundle:

```bash
python transformers/export_ensemble_inputs.py \
  /path/to/completed/run \
  transformers/results/2026-11-28/runs/<run-name>/ensemble
```

The exporter verifies the original completion manifest before reading our own source pickle. It needs
`probs.pkl`, `rows.json`, `config.json`, `decoding.json` and `complete.json`; `--manifest` can point to
a preserved `source-complete.json` instead. It refuses to overwrite an existing extract. The output
requires NumPy and JSON only, with no credentials or Drive access.
