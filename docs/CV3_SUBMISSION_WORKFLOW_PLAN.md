# Reusable CV3 submission workflow

**Confirmed for implementation and both CV3 submissions.** One reusable notebook is agreed.
The user approved implementation, validation and separate mBERT/mDeBERTa uploads.
XLM-R training and heterogeneous ensembles remain outside this task.

**Completed:** [`07_cv3_submissions.ipynb`](../transformers/07_cv3_submissions.ipynb),
shared preparation and separate Kaggle adapter implemented. All 33 focused tests,
Ruff lint/format checks and real prepare-only Jupyter runs for both models passed.
mBERT reproduces its original probability arrays and CSV exactly; mDeBERTa
reproduces its saved metrics. Both approved submissions completed:
mBERT **59108413 / 0.65367**, mDeBERTa **59108416 / 0.62908**.
[Receipts, metrics and checksums](../transformers/results/2026-11-29/README.md)
are preserved separately from solo results. No training or repository migration occurred.

## Goal and fixed context

Prepare and submit two separate within-family ensembles:

- mBERT: selected LR `5e-5`, folds 0/1/2.
- mDeBERTa: selected LR `3e-5`, folds 0/1/2.

Support the same workflow for XLM-R large, selected LR `1e-5`, once fold 2 completes.
Reject incomplete or missing folds rather than silently producing a two-fold average.
This is prediction averaging, not weight averaging or the arithmetic mean of CV scores.

This notebook does not train or rerun model inference: it combines already-saved predictions.
All six mBERT/mDeBERTa fold probability snapshots are local and verified. The mBERT average
reproduces its existing ensemble probabilities and submission exactly. The mDeBERTa average
reproduces the previously saved ensemble F1. No training or model-weight download is required.
See [the readiness assessment](REPOSITORY_STRUCTURE_PLAN.md#immediate-readiness-one-averaged-fold-submission-per-model).

## Design tree

```text
One reusable notebook [settled]
|
+-- Execution location: local-first [settled]
|   +-- Notebook setup and snapshot-root handling
|
+-- Submission interaction: prepare-only default, explicit upload [settled]
|   +-- Explicit upload action, rerun safety and receipt handling
|
+-- Baseline scope: fixed equal-weight CV3 and existing decoder [settled]
    +-- Membership, averaging/decoding invariants and supported model presets

All branches settled
  -> User confirms shared understanding
  -> Inspect remaining code/tooling facts
  -> Implement, validate, prepare candidates, submit and collect scores
```

The three independent frontier decisions are settled. The user's conditional preference for
local execution is satisfied: both models are trained, and all required predictions are local.

| Decision | Recommendation | Status |
| --- | --- | --- |
| Q1: execution location | Local-first, using the existing snapshots; allow a configurable snapshot root | Confirmed |
| Q2: submission interaction | Preparation by default; a separate explicit upload action for each model, with duplicate detection | Confirmed |
| Q3: baseline scope | Within-family CV3 only; equal probability weights and unchanged existing decoder; mixed-model work separate | Confirmed |

## Proposed implementation

### One notebook, model-specific configuration

Use one new notebook in `transformers/`; select its final name after checking the existing
numbered notebook inventory. Its cells should explain and show:

1. Repository/environment setup without training, model downloads or dependency upgrades.
2. Model preset, source snapshot root and ignored output destination.
3. Verified selected members and averaging/decoding settings.
4. Candidate generation, metrics and comparison with the existing solo result.
5. CSV verification and its checksum.
6. An explicitly enabled Kaggle submission action.
7. Submission status, actual score, receipt and result comparison.

The notebook contains orchestration and readable displays, not the averaging or Kaggle
implementation. Selecting another model must not require copying notebook cells.
Submitting an ensemble must never be a side effect of importing a module or preparing a file.

### Small shared implementation outside `ner/`

Proposed new package:

```text
ensembling/
  __init__.py
  folds.py                 # verified snapshot loading, averaging, decoding and candidate export
  kaggle.py                # submission/receipt adapter
tests/
  test_fold_submissions.py
  test_kaggle_submissions.py
transformers/
  <one-new-fold-submission-notebook>.ipynb
```

Confirm the final names after inspecting existing conventions. Do not move current packages
or introduce `src/`, new training logic, abstract base classes or a plugin framework.

The training module's interface remains unchanged. New orchestration must not modify any
`ner/*.py` file: those hashes are part of the pending XLM-R recovery identity.

The folds module hides integrity checking, row/offset compatibility and candidate publication
behind a small prepare interface. The Kaggle adapter accepts a verified candidate and returns
a recorded submission result. Tests cross the same interfaces used by the notebook.

Reuse the existing decoder, probability averaging, literal competition metric and exporter
formats. Do not duplicate the NER implementation just to make a notebook look standalone.

### SOLID, applied to this task

| Principle | Concrete application |
| --- | --- |
| Single responsibility | Prediction preparation is separate from publishing to Kaggle; notebook cells only coordinate/display |
| Open/closed | Add XLM-R through a model preset and complete snapshots, not another copied notebook |
| Liskov substitution | Any supported model preset satisfies the same complete-three-fold and snapshot-schema requirements; incomplete XLM-R is rejected, not special-cased into success |
| Interface segregation | Preparing a CSV requires neither Kaggle credentials nor submission calls; uploading requires no model training/inference |
| Dependency inversion | Inject the Kaggle command runner for tests; keep command execution in its adapter and use existing prediction helpers |

Do not claim SOLID requires an inheritance hierarchy. Prefer plain functions and small typed
data records where they express the real variation.

## Integrity and reproducibility requirements

- Require three distinct folds, one model family, the frozen selected LR and compatible settings.
- Verify snapshot hashes against source manifests and probability-array hashes against metadata.
- Require identical labels, texts, row identities and offsets within the family.
- Validate array shapes, finite/bounded probabilities and normalization before averaging.
- Preserve the original float16 probability behavior so the mBERT average remains reproducible.
- Average probabilities equally, then decode once with the saved threshold/aggregation/BIO settings.
- Reassemble all 477 IDs in official order; require valid lists of exact original-text substrings.
- Record member IDs, source hashes, averaging weights, decoder settings, metrics and CSV checksum.
- Rerunning preparation must verify and reuse the identical candidate, or explicitly reject
  conflicting artifacts; never overwrite a submitted candidate with different predictions.
- Keep full model weights, optimizer state and raw Drive archives out of this workflow.

Local development scores use teacher-label Half B; Gold26 remains report-only. Do not tune
thresholds, weights or membership using public Kaggle scores during this baseline implementation.
No claim is made that fold averaging must improve the leaderboard result.

## Submission safety

Submission uses a clearly labeled filename and description, distinct from the existing solo files.
Persist an intent record before uploading, then the returned numeric submission ID and receipt.
Check local receipts and relevant remote submissions before retrying.

A network error after upload is ambiguous: reconcile with Kaggle before another upload. Do not
promise atomic exactly-once behavior from a CLI workflow or silently retry a possibly accepted
submission. A pending score is pending, not success with a fabricated score or failure.

The adapter should report authentication, rate-limit, validation and scoring failures explicitly.
Use bounded status checks; no unbounded polling or automatic resubmission.
Never put credentials in notebook output, source files or saved receipts.

## Implementation and validation sequence

1. Settle Q1-Q3 and obtain the user's confirmation of shared understanding.
2. Inspect notebook numbering, existing helper behavior, runner availability and test/lint commands.
3. Add the shared modules, focused tests and thin notebook without restructuring existing paths.
4. Run the smallest relevant test set and existing applicable lint/format checks.
5. Execute the notebook's preparation cells for mBERT and mDeBERTa against actual saved snapshots.
6. Reproduce the existing mBERT average/submission exactly; reproduce saved mDeBERTa metrics,
   export its CSV and verify all test IDs and locations.
7. Verify XLM-R selection currently fails clearly on its missing fold-2 snapshot.
8. Perform each approved submission once and retrieve the actual public score.
9. Save receipts and update the result registry/guides, preserving the earlier solo records.

Focused tests should cover correct three-fold preparation, row/offset/label mismatches, missing
or damaged folds, malformed predictions, deterministic reruns, submission refusal for changed
candidates, duplicate detection, ambiguous upload reconciliation and pending-to-complete receipts.
Tests must use tiny fixtures and an injected runner; they must never upload to Kaggle.

## Structure and completion

Use current snapshot paths initially and write bulky/local outputs under the existing ignored
artifact destination. The [repository structure proposal](REPOSITORY_STRUCTURE_PLAN.md) remains
a later migration: no folder moves, no deletion of `xml_run/`, and no changes to recovery inputs.

Completion requires a reusable tested notebook, reproducible verified candidates, two separately
identified completed Kaggle submissions with actual scores, and preserved receipts/hashes.
If scoring is still pending or any gate fails, report the exact incomplete state.

This draft does not authorize mixed-architecture ensembling, new training, data generation,
package reorganization or an automatic XLM-R submission before all its selected folds exist.
