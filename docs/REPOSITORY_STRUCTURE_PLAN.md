# Repository structure and next submission steps

Plan only, 29 November 2026. No folders were moved, no imported files were deleted, and
no averaged-fold submissions were uploaded during this assessment.

**Subsequent implementation:** both CV3 submissions are now complete. The
[reusable notebook and result records](../transformers/results/2026-11-29/README.md)
preserve mBERT **0.65367 / 59108413** and mDeBERTa **0.62908 / 59108416**.
The structure migration below remains a proposal; no folders were moved.

## Immediate readiness: one averaged-fold submission per model

These are two separate ensembles: three mBERT checkpoints averaged into one mBERT prediction,
and three mDeBERTa checkpoints averaged into one mDeBERTa prediction. They are not yet a mixed
mBERT + mDeBERTa ensemble. Average token probabilities, then decode once; do not average CSV
strings, F1 scores or model weights.

| Model | Selected folds | What is ready | What is still needed |
| --- | --- | --- | --- |
| mBERT | Folds 0/1/2, LR `5e-5` | Existing local averaged submission and full ensemble manifest verified; re-averaging reproduces probabilities and every submitted location list exactly | Stage the CSV under a clear CV3 filename, record its verification and submit after approval |
| mDeBERTa | Folds 0/1/2, LR `3e-5` | All three local probability snapshots verified; re-averaging reproduces saved Drive ensemble F1 | Export the reconstructed averaged CSV, verify its identity/format, record provenance and submit after approval |

No retraining, GPU, model-weight download or new Drive authorization is needed for either.
The mDeBERTa notebook already exported an ensemble on Drive; using verified local probabilities
avoids needing another Drive download.

The assessment verified hashes for all six fold probability snapshots and source config/decoding/
submission files, identical per-family texts, row metadata, label order and token offsets, finite
normalized probabilities, and all 477 official test IDs/texts. The existing mBERT ensemble's
complete manifest passed, and its averaged probabilities/decoded locations were reproduced exactly.
mDeBERTa's reconstructed scores match the previously downloaded Drive ensemble metrics.

| Averaged model | Half-A F1 | Half-B F1 | Gold26 F1 | Kaggle public F1 |
| --- | ---: | ---: | ---: | --- |
| mBERT CV3 | 0.89049338 | 0.89968652 | 0.81578947 | 0.65367 |
| mDeBERTa CV3 | 0.90447400 | 0.86461538 | 0.81578947 | 0.62908 |

Half A/B use teacher pseudo-labels; Gold26 is small/report-only. These scores are not predictions
of leaderboard performance. The original assessment confirmed three recent **solo**
Transformer submissions; the later CV3 results are recorded above separately.

Current mBERT averaged CSV:

```text
transformers/artifacts/overnight-20261128/results/
  ensembles/05-mbert-81e05d78d61e/submission.csv
```

All six fold probability inputs are under:

```text
transformers/results/2026-11-28/runs/<saved-run-id>/ensemble/
  metadata.json
  probabilities.npz
```

Original submission sequence (now completed, with checksum-based filenames):

1. Reuse the verified mBERT CSV; export mDeBERTa from the existing equal-fold probability average.
2. Check exact `text_id,locations` columns, all 477 IDs/order, list syntax and original-text substrings.
3. Save member IDs, source/array hashes, equal weights, decoder settings and candidate CSV hashes.
4. Submit separately with names such as `mbert_cv3_lr5e-5.csv` and `mdeberta_cv3_lr3e-5.csv`.
5. Retrieve each actual Kaggle score and preserve its numeric ID and checksum. Do not overwrite
   the solo records or describe either submission as a mixed-model ensemble.

## Structure principles

The repository should answer four questions quickly:

- **What do I run?** Numbered notebooks and small launch/export commands.
- **Where is the reusable implementation?** `ner/`, `evaluation/` and tests.
- **What is the latest result?** A concise results index with run IDs and submission receipts.
- **What is evidence versus a disposable download?** Reviewable snapshots versus ignored artifacts.

Keep the current domain-oriented modules. A migration to `src/ner`, a new framework or another
training implementation would add risk without solving navigation. Prefer a deeper existing
training interface and small external adapters over spreading recovery knowledge through notebooks.

Distinguish three artifact types explicitly:

| Type | Purpose | Location/policy |
| --- | --- | --- |
| Full run/checkpoint bundle | Training continuation or inference on new texts | Drive; complete manifest and actual weights required |
| Reviewable result snapshot | Metrics, recipe, saved test probabilities and receipts | Git, within size/data policy; `source-complete.json` does not make it a full bundle |
| Temporary local material | ZIPs, downloads, raw logs, environments and working submission copies | Ignored artifacts; not a second source of truth |

## Proposed eventual tree

This is the target layout, **not a claim that these paths exist yet**:

```text
README.md                       # project overview and short navigation
docs/
  README.md                     # current guides first; dated history second
  training.md                   # runtime, Drive, W&B and recovery guide
  evaluation.md                 # folds, A/B, Gold26 and literal metric policy
  plans/
    xlmr-resume-2026-11-29.md
  history/
    migration-2026-11-28.md
    colab-readiness-2026-11-28.md
data/                           # retain current filenames and fold identities
ner/                            # retain package location and training implementation
evaluation/                     # retain literal scorer and shared domain classifier
tests/
analysis/
  eda.ipynb
  adversarial_validation.ipynb
transformers/
  README.md                     # notebook/command index, links to guides and results
  00_tokenizers.ipynb
  01_data_mix.ipynb
  02_optimization.ipynb
  03_xlmr_large.ipynb
  04_mdeberta.ipynb
  05_mbert.ipynb
  06_train_sequence.ipynb
  ...                           # other existing numbered notebooks, retained
  run_sequence.py
  prepare_remaining.py
  export_ensemble_inputs.py
  requirements-colab.txt
pseudo_label/                   # preserve tools and required output paths
synthetic/                      # preserve notebooks and required output paths
generation_pilot/               # separate bounded pilot, not production synthetic data
results/
  README.md                     # latest comparisons and links; no stale live-status claims
  2026-11-28/
    summary.csv
    runs/<saved-run-id>/         # retain immutable run names and source hashes
  ensembles/
    mbert-cv3-lr5e-5/
    mdeberta-cv3-lr3e-5/
    ...                         # later mixed-family outputs, separately identified
  submissions/
    index.csv                   # receipt registry; refer to existing prediction files
artifacts/                      # ignored, local only
  drive-imports/<date>/
  submissions/<date>/
  audits/<date>/
  runtime/                      # only if a project-local environment is still needed
```

The training outputs on Drive keep their current paths and names. The proposed readable ensemble
directories are **local result snapshots**, not renamed Drive runs. Avoid duplicating the same CSV,
probabilities or raw dataset across multiple tracked directories merely for navigation.

Each ensemble snapshot should contain a small membership/weight record, decoder settings, metrics,
prediction checksum and submission receipt. Include averaged target probability arrays if useful
and within repository policy; otherwise store a verified Drive reference. Keep large recovery
files, optimizer state and full sentence-validation payloads off Git.

## Naming and result reporting

Use readable labels in indexes without renaming machine identities:

- `mbert-fold0`: one checkpoint, not CV3.
- `mbert-cv3`: equal probability average of selected folds 0/1/2.
- `mdeberta-cv3`: the corresponding within-family average.
- `xlmr-large-cv3`: available only after XLM-R fold 2 completes.
- `mix-mbert-mdeberta-xlmr`: a cross-family ensemble, with its method recorded explicitly.

Every index row should include model/family, saved run or ensemble ID, selected LR, folds,
training recipe, artifact reference and checksum, label-source-qualified local metrics,
Kaggle submission ID and actual public/private scores when available.

Keep **mean source CV F1**, **averaged-model Half-B F1**, **Gold26 F1** and **Kaggle public F1**
in different columns. Averaging three model predictions is not averaging their validation scores.
If folds are combined inside a family, that family contributes one input to a later mixed ensemble.

Current status belongs in the results index. Date old health checks and mark them historical;
do not scatter claims that a runtime is still running throughout guides.

## Staged migration: safe order

### Stage 0: now, navigation only

Add this proposal and link it from the root README. Retain all existing implementation, notebooks,
results and data paths. Finish the two CV3 submission preparations using current paths.
Do not move or remove `xml_run/`, repack downloads, or create a second copy of large weights.

### Stage 1: while XLM-R recovery is pending

After separate approval, add concise documentation/results indexes pointing to the existing
locations. A new results/submission registry can reference existing files without moving them.
Keep the recovery source checkout and preserved notebooks unchanged.

Do **not** move `ner/`, change its code, rename its required inputs, or run a bulk formatter there:
the recovery identity compares those hashes. The same caution applies to helpers and prepared
notebooks needed to reconstruct the original run.

### Stage 2: after recovery and final artifacts are verified

With a cleanly identified worktree, move only reviewable docs/results using `git mv`, and update
their references in one coherent change. Retain date folders, run IDs, manifests and file contents.
Create the results/submission indexes before retiring the old navigation so nothing becomes hidden.

Move the two root analysis notebooks only after checking their relative data/output paths and
assignment links. Leave the numbered Transformer notebooks in their current directory; their
launcher expects that layout. Do not add symlink indirection or duplicate notebooks as a shortcut.

### Stage 3: targeted local cleanup, separately approved

Inspect `xml_run/` before touching it. Identify what each imported file corresponds to, verify
it against the existing Drive/snapshot evidence, and move only needed material to the ignored
import/audit location. Delete only individually identified redundant files after approval.
Do not delete the whole folder merely because another copy seems to exist.

For older `transformers/artifacts/`, inventory the dated audits, receipts and rescue evidence first.
Move retained local evidence to the proposed ignored artifact tree only after updating references;
never discard the only verified provenance or receipt. Environments and caches are separate from
experiment evidence and require separate cleanup decisions.

## Migration acceptance gates

- Required training/input/helper hashes and saved run configs remain unchanged where recovery relies on them.
- No model weights, optimizer/RNG state, credentials, raw rescue archives or local environments enter Git.
- Every moved tracked file retains its original content hash; manifests still resolve to their intended files.
- All Markdown links and intended notebook/command paths resolve after the move.
- Submission IDs, scores, candidate hashes and membership records survive unchanged.
- Every ensemble explicitly identifies its folds, averaging method and decoder.
- If executable paths/imports change, run the relevant existing notebook-launcher, artifact and data tests;
  do not rerun real GPU training to validate file organization.
- Review `git diff --check` and the staged file list before committing. Do not include unrelated local work.
- Keep Drive paths and immutable backup contents untouched throughout this repository migration.

No package reorganization, dataset relabeling, model change, ensemble tuning or training restart
is part of the structure migration.
