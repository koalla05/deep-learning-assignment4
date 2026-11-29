# Copilot handoff: XLM-R recovery and submitted ensembles

Updated 29 November 2026, after the fold1 retrieval and GPU availability probes.
This is the current handoff; earlier notes under `transformers/artifacts/` are
historical. **This document does not authorize training, GPU allocation,
submissions, pushes or directory cleanup.**

## Outcome and next objective

mBERT and mDeBERTa equal-weight three-fold submissions are complete. Solo XLM-R
fold0 is also submitted and remains the strongest public result among these.
XLM-R fold0 and fold1 compact predictions are now local; only fold2 needs
continued training before an XLM-R CV3 submission can be prepared.

The next implementation objective is a safe, dedicated **fold2 continuation**,
not retraining fold1 or rerunning LR trials. Training stays on the original
Colab Google account through its isolated secondary-account profile. The current
authenticated Kaggle account is for submissions, not training.

Start with [recovery preparation](../transformers/recovery/README.md), then the
[full recovery roadmap](../transformers/XLMR_RESUME_PLAN_2026-11-29.md).
Do not confuse zero-based fold numbers with the two training stages.

## Actual Kaggle results

Competition: `kse-ua-location-extraction-2026`.

| Prediction | Public F1 | Submission ID |
| --- | ---: | --- |
| XLM-R large, solo fold0 | **0.65568** | 59106075 |
| mBERT, equal-weight CV3 | **0.65367** | 59108413 |
| mBERT, solo fold0 | 0.63436 | 59057824 |
| mDeBERTa, solo fold0 | 0.63609 | 59057837 |
| mDeBERTa, equal-weight CV3 | **0.62908** | 59108416 |

mBERT CV3 improved by **0.01931** over its own solo and trails solo XLM-R by
**0.00201**. mDeBERTa CV3 fell **0.00701** below its own solo and trails solo
XLM-R by **0.02660**. These differences do not establish statistical significance.
No thresholds, weights or members were retuned after the scores arrived.

Receipts, exact submitted CSVs, hashes and local metrics:
[CV3 results](../transformers/results/2026-11-29/README.md),
[solo results](../transformers/KAGGLE_RESULTS_2026-11-28.md), and the root
[assignment report](../README.md).

## XLM-R state and evidence

Selected family: `03-xlmr-large-626046ae0a7c-lr1e-05-fold{0,1,2}`,
encoder `FacebookAI/xlm-roberta-large`, LR `1e-5`.

| Fold | State | Half-B F1 | Gold26 F1 |
| --- | --- | ---: | ---: |
| 0 | Complete, local compact snapshot, solo submitted | 0.89589905 | 0.81578947 |
| 1 | Complete, compact snapshot retrieved and verified | 0.89456869 | 0.84210526 |
| 2 | Incomplete sentence stage; recoverable at step 1500 | Not final | Not final |

Fold1's complete Drive bundle, including weights, passed fresh SHA-256 checks.
Only a **774,346-byte** compact archive was downloaded. Its probabilities
reproduce all **477** original submission rows and Half-A/B/Gold26 metrics
exactly. Fold0/fold1 recipes, texts, row identities and token offsets match.
Fold1 has not been submitted separately.

Compact snapshots live in
`transformers/results/2026-11-28/runs/<run>/ensemble/`.
Fresh evidence and original fold2 config/provenance are in
[`transformers/results/2026-11-29/recovery/`](../transformers/results/2026-11-29/recovery/).
Model weights and full recovery state remain on Drive.

Active Drive root: `MyDrive/dl-a4-ner-training-20261128/`.
Immutable earlier rescue: `MyDrive/dl-a4-ner-migrated-20261128/`.
Fold2 recovery point, relative to the active root:

```text
runs/03-xlmr-large-626046ae0a7c-lr1e-05-fold2/
  work/stage-1/checkpoints/checkpoint-1500/
```

All 11 checkpoint entries were reverified, including optimizer, scheduler,
scaler, RNG, Trainer state and observations. The checkpoint is approximately
**6.262 GiB**. Step 1750 is incomplete; never select it. Interruption cause
remains unknown. Historical sequence `running` flags do not prove live training.

## Environment, estimate and launch gates

The original environment records Python **3.13.16**, torch **2.14.1+cu130**,
transformers **5.0.0**, accelerate **1.12.0** and FP16. The fresh CPU audit
had Python 3.13.18, CPU torch, transformers 5.22.1 and accelerate 1.15.0.
This proves environment drift, not the next GPU runtime's actual package set.
The archived provenance contains the full original inventory.

H100 allocation was rejected. A100 allocation returned service unavailable,
including one bounded retry; this is not proof of missing entitlement.
No GPU was allocated or benchmarked. The CPU helper was stopped and the final
account check showed no active sessions. Recheck availability only with approval.

Measured fold1 stage durations give approximately **76.95 minutes** of remaining
sentence work plus **44.60 minutes** of synthetic training. Budget **2-3 hours
on a comparable T4**, including ordinary setup/export overhead but excluding
queues, authorization and exceptional environment repair. Faster-GPU estimates
must use observed throughput; device names alone do not justify speedup claims.

Before any model updates:

1. Protect and verify an independent full checkpoint outside rotating `work/`.
   No new protected copy was made during this retrieval. Check actual Drive
   quota and VM scratch; do not download recovery weights onto the nearly-full laptop.
2. Restore compatible packages and verify all six input hashes and 14 `ner/*.py`
   hashes against original provenance. Do not edit/spoof provenance or bypass guards.
3. Complete the dedicated stage1 interruption/resume test and execution adapter
   specified in the roadmap. Existing preparation tests do not establish GPU
   optimizer/scheduler/RNG continuity.
4. Check fold exclusions, exact tokenized counts, disposable full-window memory
   preflight, one Drive writer, original W&B identity and explicit launch approval.
5. Resume through `ner.train.run_or_load` with the exact saved `RunConfig`.
   Preserve the **2642-step** sentence target: **1142 steps remain**, then four
   original synthetic epochs. Keep batch 2, accumulation 16, seed 42 and 256/64 windows.

The saved config has `precision="auto"`, but `ner.train.run` restores recorded
FP16 from provenance even on newer GPUs. Do not change config to BF16 or modify
the serialized recipe. The read-only checker also requires the original Python
patch; the training module itself only enforces package/source/input equality.

Require absolute progress beyond 1500, continuing LR, a valid new checkpoint,
both completed stages and a verified final bundle. Then export fold2 compact
inputs and prepare XLM-R CV3. Full-state production resumption is **not yet tested**.

## Implemented preparation and submission interfaces

| File | Responsibility |
| --- | --- |
| `transformers/recovery/collect_xlmr.py` | Read-only source verification and compact result collection outside Drive |
| `transformers/recovery/preflight_xlmr.py` | Read-only checkpoint/reference/environment checks; never launches training |
| `ensembling/folds.py` | Verified fixed-member equal averaging, unchanged decoding and immutable candidates |
| `ensembling/kaggle.py` | Explicit upload, durable intent/receipts, duplicate protection and bounded refresh |
| `transformers/07_cv3_submissions.ipynb` | One reusable notebook; `MODEL` selector, `UPLOAD=False`, `CHECK_STATUS=False` |

The notebook rejects missing folds; never label a partial XLM-R average as CV3.
Selected mBERT members are `05-mbert-81e05d78d61e-lr5e-05-fold{0,1,2}`;
mDeBERTa members are `04-mdeberta-2b09eaff5a62-lr3e-05-fold{0,1,2}`.
Preparation/imports do not contact Kaggle. Keep explicit uploads separate.

Complete local candidates, averaged arrays, official-text copies, intents,
receipts and executed preparation notebooks remain under ignored
`transformers/artifacts/cv3-submissions/`. Tracked
`transformers/results/2026-11-29/ensembles/` directories are compact evidence:
their manifests reference original filenames and omitted arrays. **Do not pass
those archival directories to `verify_candidate` or the submission adapter.**
Similarly, compact fold snapshots are not inputs for full-bundle `run_or_load`,
`predict_saved` or the existing `ner.cv.fold_average`.

Use the installed CLI via `uvx --offline --from kaggle --with six kaggle`.
It requires positional competition arguments. Prefer the tested adapter over
manual repeat uploads: ambiguous upload intents must be reconciled, not blindly
resubmitted. Reuse existing receipts; only explicit refresh contacts Kaggle.
Never save raw credentials or OAuth URLs.

## Ensemble and evaluation guardrails

The completed CV3 submissions are **within-family** ensembles, not heterogeneous
model blends. Future priority: XLM-R + mBERT + mDeBERTa, then XLM-R plus the
teammate's fine-tuned Ukrainian NER model. Each family's fold average counts as
one family input, not three votes.

Do not average token-array rows across different tokenizers. Use tested entity
voting or character alignment with explicit coverage and span rules.
The teammate's actual checkpoint, label mapping, permission and training/fold
provenance remain dependencies; the upstream nine-label head cannot be passed
unchanged into the current three-label probability implementation.

Half A/B use teacher pseudo-labels; Half B has repeatedly informed development
and LR selection. Gold26 is small and report-only. Do not tune weights,
thresholds or member selection on Gold26 or public scores. Preserve decoder
threshold **0.5**, token aggregation and BIO merging for the frozen CV3 baseline.
Every submission needs the 477 official IDs/order and unique, nonempty,
exact-original-text location strings.

Leave the competition scorer's existing literal regex unchanged; repairing it
would invalidate direct score comparisons and is outside this work.

## Verification and repository state

The submission workflow passed **33 focused offline tests**, Ruff checks and
real notebook preparation for both families. Recovery preparation passed
**nine focused tests** and Ruff checks, plus live Drive checksum verification
and exact local fold1 prediction reproduction. All training-source/input hashes
remained unchanged.

Known working interpreter: `generation_pilot/artifacts/runtime/bin/python`.
Focused offline commands:

```bash
generation_pilot/artifacts/runtime/bin/python -m unittest discover -s tests -p 'test_*submissions.py' -v
generation_pilot/artifacts/runtime/bin/python -m unittest discover -s tests -p 'test_xlmr_*.py' -v
```

The earlier CV3 implementation/results/report are committed through `48c23e8`
on `herman/transformers-training`. The newer retrieval, recovery adapters,
evidence and documentation are currently **uncommitted**; inspect the worktree
before editing. Nothing was pushed. This handoff update also makes no commit.
Preserve unrelated edits and leave root `xml_run/` untouched.

Repository migration remains a proposal, not an executed change:
[structure plan](REPOSITORY_STRUCTURE_PLAN.md).
The [CV3 workflow plan](CV3_SUBMISSION_WORKFLOW_PLAN.md) explains the implemented
interface/seam choices. [Kaggle runtime research](KAGGLE_XLMR_RUNTIME_RESEARCH_2026-11-29.md)
is an alternative feasibility note, not the selected training platform.
