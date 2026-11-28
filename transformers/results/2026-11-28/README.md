# Completed Transformer results

`summary.csv` indexes the completed runs, their metrics and their ensemble input paths. Actual Kaggle
scores have separate columns from local teacher-label scores. `STATUS.md` records the unfinished
queue at collection time; it is not a live training monitor.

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
