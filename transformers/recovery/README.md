# XLM-R recovery notes

We retrieved the completed XLM-R fold1 predictions on 29 November 2026, but did not
resume fold2 before the deadline. Training used Colab; Kaggle was used for submissions.

## Saved state

| Selected fold | State | Local compact inputs | Half-B F1 | Gold26 F1 |
| --- | --- | --- | ---: | ---: |
| `fold0` (first) | Completed, submitted | Available | 0.89589905 | 0.81578947 |
| `fold1` (second) | Completed, retrieved today | Available | 0.89456869 | 0.84210526 |
| `fold2` (third) | Interrupted in sentence stage | Not available | Not final | Not final |

Both completed folds are under
[`../results/2026-11-28/runs/`](../results/2026-11-28/runs/).
Their original model weights remain on Drive. Compact inputs are not full
inference or recovery bundles. Fold1 has not been submitted to Kaggle.
The existing XLM-R public score **0.65568** belongs to solo fold0.

The second-fold download was only **774,346 bytes**, not a model-weight archive.
Its complete Drive bundle, including weights, passed SHA-256 verification again.
Locally, every one of its 477 submission rows and its Half-A/B and Gold26 metrics
were reproduced exactly from the extracted probabilities. Its recipe, texts,
row identities and tokenizer offsets match fold0. Full CV3 preparation correctly
rejects the missing fold2; do not silently substitute a two-fold average.

[`../results/2026-11-29/recovery/`](../results/2026-11-29/recovery/)
holds the Drive audit, original fold2 config/provenance, local verification
and historical sequence logs. Those logs are not a live monitor.

## Recovery point and environment

Active root: `MyDrive/dl-a4-ner-training-20261128/`.
Resume only `03-xlmr-large-626046ae0a7c-lr1e-05-fold2`, from
`work/stage-1/checkpoints/checkpoint-1500`.
All 11 recovery-state files passed fresh checksums, including Adam optimizer,
scheduler, FP16 scaler, RNG, Trainer state and observations. Step 1750 remains
an incomplete save, not a recovery point.

Keep the original 2642 sentence-stage steps: 1142 remain, then run the
original four synthetic epochs. Preserve LR, batch 2, accumulation 16, seed 42,
window/stride 256/64 and all other recipe fields. Do not regenerate labels,
change folds, restart warmup, switch to BF16 or reset the optimizer.
`ner.train.run` explicitly restores saved FP16 precision even on a BF16-capable
GPU; the serialized config's `precision="auto"` must remain unchanged.

Our CPU retrieval runtime had different package versions:

| Setting | Original run | Fresh CPU audit |
| --- | --- | --- |
| Python | 3.13.16 | 3.13.18 |
| torch | 2.14.1+cu130 | 2.14.1+cpu |
| transformers | 5.0.0 | 5.22.1 |
| accelerate | 1.12.0 | 1.15.0 |

CPU torch is expected on CPU; it does not establish the next GPU runtime's torch
build. Inspect that runtime before installing anything, restore mismatches from
official package sources, restart its interpreter, and rerun provenance checks.
The training module rejects package, source or input mismatches.
The preparation checker additionally requires the original Python patch version;
the training module itself does not enforce Python equality. These are distinct compatibility checks.

## Hardware availability and time estimate

Compute credits did not guarantee a GPU. Our allocation checks returned:

| Request | Actual response | Interpretation |
| --- | --- | --- |
| H100 | Backend rejected accelerator | Not allocatable in this probe; entitlement/quota cause not established |
| A100 | Service unavailable, including one bounded retry | Allocation unavailable now; not proof of ineligibility |

We did not obtain a GPU or benchmark faster hardware. T4 remains our measured
compatibility baseline; the allocation errors do not establish account ineligibility.

The completed fold1 history measured sentence-stage runtime **10,680.499 s**
for 2642 steps and synthetic-stage runtime **2675.814 s** for 524 steps.
An approximate T4 continuation budget is:

```text
sentence remainder = 10680.499 * (2642 - 1500) / 2642 / 60 = 76.95 min
synthetic stage    = 2675.814 / 60                        = 44.60 min
combined           =                                     121.54 min
```

That proportional estimate includes the original stage's checkpoint/evaluation
overhead, which is not uniform across steps. It is not an exact scheduler.
Allow roughly another 20-45 minutes for environment setup, verification,
model loading and final export: about 2-3 hours on a comparable T4, excluding
allocation queues, interactive authorization and exceptional package repair.

For a faster GPU, budget `76.95 / s1 + 44.60 / s2 + overhead` minutes, where
`s1` and `s2` are measured stage speedups, not device-name assumptions. If both
stages actually improve 2x, the stage budget is 60.77 minutes; at 3x it is
40.51 minutes, before overhead. These are conditional scenarios, not A100
or H100 predictions.

## Collection and preflight commands

`collect_xlmr.py` collects and verifies results without changing Drive files. Run it on a
CPU runtime, with the existing `export_ensemble_inputs.py` beside it:

```bash
python transformers/recovery/collect_xlmr.py \
  --root /content/drive/MyDrive/dl-a4-ner-training-20261128 \
  --output /content/xlmr-compact-export \
  --exporter transformers/export_ensemble_inputs.py
```

It refuses an export inside the source Drive root or an existing destination,
verifies complete state, then emits a compact ZIP outside Drive. Its source
pickle is our own trusted bundle, not an arbitrary downloaded pickle.

`preflight_xlmr.py` checks recovery inputs; it does not launch training:

```bash
CUDA_VISIBLE_DEVICES=0 python transformers/recovery/preflight_xlmr.py \
  --runs-root /content/drive/MyDrive/dl-a4-ner-training-20261128/runs \
  --protected-checkpoint /content/drive/MyDrive/dl-a4-ner-training-20261128/recovery-snapshots/xlmr-fold2-step1500/checkpoint-1500 \
  --report /content/xlmr-resume-preflight.json
```

Run it in the prepared repository containing this adapter and the independently
archived fold2 references. It uses the existing checkpoint/bundle helpers,
compares the entire recipe and provenance with the archived audit, reports
environment/storage/GPU mismatches, and never loads or updates model weights.
Reports are exclusive-create. A passed report does not establish optimizer or RNG continuity.

## Requirements for a later continuation

Use the saved `RunConfig` through `ner.train.run_or_load`, not a weight-only warm start.
The original source commit is `f3ab31118ed1833497a79b3a4c51823101a76b8d`;
the archived provenance records the full package inventory and original W&B run `vml2qmlg`.

Before resuming:

1. Make and verify a complete independent recovery copy outside rotating `work/`;
   check actual Drive quota and VM-local scratch. The 6.262-GiB checkpoint,
   optimizer, new saves and protected copy must fit. Allow roughly 25 GiB free
   after making the protected copy; keep these files on Drive, not the laptop.
2. Recreate the package environment, verify all original sources and six input
   hashes, reconstruct tokenized fold2 counts/exclusions, and run the existing
   disposable full-window memory preflight. Preserve FP16 on faster hardware.
3. Add a stage1 interruption/resume test through `run_or_load`, including a newer
   partial save, optimizer/scheduler/RNG restoration, unchanged scheduled total
   and the transition to stage2. The preparation tests do not prove full-state GPU resumption.
4. Confirm one Drive writer and the original W&B identity.
5. Require absolute progress beyond 1500, continuing LR, a valid next checkpoint,
   completion of both stages and final manifest verification. Export fold2
   compact inputs, then use `07_cv3_submissions.ipynb` with `MODEL="xlmr"`.

We did not change the original checkpoint or training inputs, make a new protected
copy or launch training during retrieval.

Validation: nine focused collection/preflight tests and Ruff lint/format checks
passed. The live retrieval supplied independent full-bundle/checkpoint checksums
and exact compact-prediction checks; no production GPU resume was tested.
