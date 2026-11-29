# XLM-R recovery and ensemble roadmap

Planning only, 29 November 2026. No runtime, training, new inference, ensemble or submission
was launched while writing this plan.

Subsequent update: the selected fold-0 solo XLM-R submission **59106075** completed on
29 November with public F1 **0.65568**, without resuming training. Phase F is complete;
recovery and ensemble phases remain unexecuted. See [the submission record](KAGGLE_RESULTS_2026-11-28.md).

Later preparation update: **fold1 compact probabilities and reports are now local**,
with fresh full-Drive-bundle/checkpoint checksums and exact prediction verification.
Training stays on the original Colab account; Kaggle is for submissions.
The H100 allocation probe was rejected and A100 allocation returned service
unavailable twice, so no faster-GPU environment was verified. A read-only
preflight adapter now exists; the dedicated execution adapter and stage1
continuation test remain launch gates. See [recovery preparation](recovery/README.md).

## Decision and priorities

Continue on the same Google account, **gavva0908@gmail.com**, using the existing data and
unchanged experiment. Resume only XLM-R large fold 2 from its verified sentence-stage
checkpoint 1500. Do not repeat learning-rate trials, retrain completed folds or regenerate data.

There are four distinct deliverables:

1. A completed and verified XLM-R large fold-2 bundle.
2. A **solo XLM-R large** Kaggle submission, using the already-selected fold-0 checkpoint.
3. Priority ensembles: **XLM-R large + mBERT + mDeBERTa**, then
   **XLM-R large + the teammate's fine-tuned EvanD Ukrainian NER model**.
4. An optional XLM-R three-fold average, primarily for comparison and as a later ensemble input.

Deliverables 2 and the first ensemble can use completed fold-0 outputs now; they do not depend on
fold-2 recovery. A trained checkpoint from the teammate is a separate dependency, not something
to wait for before recovering fold 2.

### What folds mean

The source sentences and synthetic posts each have three fixed folds. A **fold-k model** trains
on the other two folds and uses fold k for validation. Thus fold 0 trains on folds 1 and 2;
fold 1 trains on folds 0 and 2; fold 2 trains on folds 0 and 1. All three use the same recipe
but learn separate weights. Each model then predicts all competition posts.

This is different from the two **training stages**: sentences first, synthetic posts second.
It is also different from learning-rate trials, which compare two recipes on fold 0.

Kaggle CLI verified the existing submissions on 29 November:

| Submission | Checkpoint used | Public F1 | Submission ID |
| --- | --- | ---: | --- |
| mBERT solo | `05-mbert-81e05d78d61e-lr5e-05-fold0` | 0.63436 | 59057824 |
| mDeBERTa solo | `04-mdeberta-2b09eaff5a62-lr3e-05-fold0` | 0.63609 | 59057837 |

Both are complete **single-model, fold-0** submissions, not fold averages. Training additional
folds does not change those submitted checkpoints. See [the solo submission record](KAGGLE_RESULTS_2026-11-28.md).

## Verified recovery evidence

Active Drive root:

```text
MyDrive/dl-a4-ner-training-20261128/
```

The immutable earlier rescue remains `MyDrive/dl-a4-ner-migrated-20261128/`.
Do not modify that rescue or use it to roll back newer active outputs.

| Item | Verified state |
| --- | --- |
| XLM-R large selected LR | `1e-5`, selected using final Half-B development F1 |
| Selected fold 0 | Complete; Half-B F1 `0.89589905`, Gold26 F1 `0.81578947` |
| Selected fold 1 | Complete; full bundle SHA-256 verified, including final weights/probabilities |
| Fold-1 scores | CV `0.908354`, synthetic `0.93201345`, Half B `0.89456869`, Gold26 `0.84210526` |
| Fold 2 | Incomplete; no final model, metrics or run completion manifest |
| Latest valid fold-2 checkpoint | Stage 1, step `1500/2642`, epoch `1.1355418836` |
| Checkpoint 1500 | All 11 manifest entries verified, including optimizer, scheduler, scaler and RNG |
| Checkpoint 1250 | Present with a manifest; not independently reverified in the latest recovery audit |
| Checkpoint 1750 | Incomplete: only `config.json`; must not be selected |
| Failure cause | Unknown; stale log and partial save do not establish disk exhaustion or a CUDA failure |

Exact recovery location:

```text
runs/03-xlmr-large-626046ae0a7c-lr1e-05-fold2/
  work/stage-1/checkpoints/checkpoint-1500/
```

The local evidence is under `artifacts/20261129-drive-audit/`: `audit.json`, `recovery.json`,
queue/logs and run metadata. These are ignored local artifacts, not portable model weights.
The user-created `../xml_run/` must remain unchanged until rearrangement is explicitly requested.

### Exact continuation, not a fresh fine-tune

Restore weights **and** Adam moments, scheduler position, FP16 scaler, RNG, Trainer state,
data order and custom observations. Loading only `model.safetensors` is a warm start, not resume.

Stage 1 still has **1142 scheduled optimizer steps** remaining. Keep its original two-epoch
target and total 2642 steps; do not set another two epochs or replace the target with 0.86 epochs.
Stage 2 has not been completed and must run its original four epochs with its own new optimizer
and scheduler, as the existing implementation intends.

## Roadmap and dependencies

| Phase | Work | Exit gate | Depends on |
| --- | --- | --- | --- |
| A | Protect the recovery point and freeze an execution manifest | Independent verified recovery copy and exact recipe recorded | Existing Drive evidence |
| B | Recreate the compatible runtime and run a read-only dry run | All provenance/config/data checks pass; checkpoint 1500 selected | A |
| C | Verify the resume path with focused offline tests | Stage-1 resume, partial-save fallback and continuity checks pass | Reviewed source |
| D | Launch only fold 2 and observe first resumed progress | Absolute step advances beyond 1500; no restart or warmup reset | A, B, C; explicit execution approval |
| E | Finish both stages and validate the final bundle | Full checksums, predictions and histories pass | D |
| F | Export/submit the selected fold-0 solo XLM-R | Verified CSV and separately recorded Kaggle receipt | Completed fold 0; explicit submission approval |
| G | Build the priority three-family ensemble | Fixed membership, reproducible predictions, evaluation report | Completed fold-0 outputs; ensemble adapter tests |
| H | Integrate the teammate model and optional fold average | Compatibility/provenance checks and frozen comparisons pass | Teammate bundle; E for three-fold average |

F and G can run independently of D/E, but not concurrently inside the training kernel.
Keep heavy inference in separate processes or wait until training releases the GPU.

## A. Preservation and resource budget

Before any training writes, copy the **entire** checkpoint 1500 server-side into a new protected
recovery directory outside `runs/.../work`, for example:

```text
MyDrive/dl-a4-ner-training-20261128/
  recovery-snapshots/20261129-xlmr-fold2-step1500/checkpoint-1500/
```

Retain the original checkpoint and all recovery-state files. Verify the destination against its
completion manifest, and save source/destination hashes and sizes. A partial copy is not a backup.
The normal training code deletes checkpoints after publishing a stage, then deletes `work/`
after final export; the protected copy must survive those operations.

Checkpoint 1500 occupies **6.262 GiB**, of which weights are about 2.08 GiB and optimizer state
about 4.16 GiB. Two retained generations plus a new write can temporarily require about 18.8 GiB
of checkpoint storage alone.

Check the Google account's actual Drive quota, not only mounted `df` output. Require roughly
**25 GiB free after making the protected copy**, in addition to existing outputs, as the current
training guide recommends. Also check VM-local disk for the repository, packages, Hub cache and
temporary files. No weight download or optimizer download to the laptop is needed.

Do not free space by deleting trained artifacts, the rescue, or the only valid recovery point.
Remove only explicitly identified replaceable caches if needed, after confirming their scope.
Do not assume compute units guarantee runtime lifetime or available GPU capacity.

Planning estimate from completed fold-1 timings: remaining sentence work about **77 minutes**,
then synthetic training about **45 minutes**, plus setup, checksums, checkpoint I/O and final
evaluation. Budget roughly **2-3 hours of training/export runtime on a comparable T4**, with
additional preparation time; this is not a guarantee. Obtain runtime/compute approval before launch.

## B. Environment and dry-run gates

### Frozen experiment identity

Use the saved run config, not a newly edited notebook recipe:

| Setting | Required value |
| --- | --- |
| Run name | `03-xlmr-large-626046ae0a7c-lr1e-05-fold2` |
| Encoder | `FacebookAI/xlm-roberta-large` |
| Hub revision | `c23d21b0620b635a76227c604d44e43a9f0ee389` |
| Original source commit | `f3ab31118ed1833497a79b3a4c51823101a76b8d` |
| Stage 1 | All permitted sentences, LR `1e-5`, two epochs |
| Stage 2 | Existing synthetic posts, LR `6.6666666666666675e-6`, four epochs |
| Optimization | AdamW, linear scheduler, warmup 0.1, weight decay 0.01 |
| Batch | Microbatch 2, accumulation 16, effective batch 32 |
| Evaluation/inference batch | 4 |
| Window/stride | 256/64 |
| Precision | Recorded **FP16**, even if the new GPU supports BF16 |
| Seed | 42; unchanged shuffling and fold assignments |
| Checkpoint interval | 250 optimizer steps; two ordinary generations retained |
| Other settings | Gradient checkpointing enabled, all subtokens labeled; all saved config fields unchanged |

The saved provenance records Python `3.13.16` and these exact versions:

```text
torch==2.14.1+cu130        transformers==5.0.0
accelerate==1.12.0        numpy==2.4.6
pandas==2.2.3             pyarrow==23.0.1
matplotlib==3.10.0        wandb==0.28.1
sentencepiece==0.2.2      protobuf==6.33.6
```

The broad ranges in `requirements-colab.txt` do **not** guarantee this environment. First inspect
the fresh runtime's versions. Restore only mismatching/missing dependencies through their official
package sources, using the preserved package inventory if needed; verify CUDA compatibility.
Restart the interpreter after dependency or checkout changes.

If these versions cannot be recreated, stop: the existing run rejects package differences.
Do not edit `provenance.json`, spoof versions or bypass the guard. An environment-change experiment
would require a separate plan, new identity and explicit approval, not be presented as this resume.

Use the original source commit in a fresh runtime checkout or the preserved source archive.
The current local checkout's 14 `ner/*.py` hashes and all six input hashes matched saved provenance
when this plan was written. The original commit is locally available and matches those source hashes;
the launcher, preparation script, XLM-R notebook, `pseudo_label/tools.py` and metric also match it.
A future runtime still must repeat those checks.

### Required dry-run report, before model updates

- Verify Drive access under the same account; exercise a small temporary write in the intended output.
- Verify no other runtime/process is writing this output root. The queue lock only covers one VM.
- Compare every saved config field, all six input hashes, all `ner/` source hashes and all recorded
  package versions. Preserve auxiliary tokenizer/decoding helpers from the frozen checkout as well.
- Verify checkpoint 1500 again on Drive and require `latest_checkpoint(...)` to return exactly it.
  Fail if no checkpoint or an unexpected checkpoint is selected; do not accept silent restart.
- Confirm saved global step 1500, target 2642, stage 1, FP16, model revision and expected label order.
- Reconstruct fold-2 sentence and synthetic training frames; assert validation groups are disjoint
  from their respective training groups. Preserve exact row ordering and tokenization.
- Confirm **42,259 sentence texts/windows** for stage 1. Record actual stage-2 counts from the frozen
  loader/tokenizer rather than borrowing another fold's counts.
- Authenticate W&B without printing credentials; reuse the existing fold-2 run ID `vml2qmlg`.
  Missing W&B access is an explicit operational decision, not a reason to recreate model weights.
- Run the existing full-window memory preflight on a disposable model with the recorded FP16
  settings; write its report to a new recovery-preflight path, not over the original report.

Record the dry-run inputs, package inventory, checkpoint hash, output path, GPU, quota headroom,
run ID, counts and go/no-go result in a small execution manifest. Do not serialize secrets.

## C-D. Minimal resume driver and validation

### Recommended seam

Use the existing `ner.train.run_or_load(cfg, output, wandb_project)` interface for training.
It already validates identity, restores stage history, chooses verified checkpoints and passes
`resume_from_checkpoint` to Trainer. The custom checkpoint loader handles architecture key
conversion; do not replace it with an ad hoc raw weight load.

A small **external adapter** under `transformers/` should reconstruct `RunConfig` from the saved
JSON, including nested `DataSpec` values, run the dry-run gates, acquire the existing queue lock,
then call `run_or_load` for **only fold 2**. It should have an explicit validate-only mode and
separate execute mode. This adapter is a planned implementation, not an existing command.

Do not change `ner/*.py` merely to add orchestration: those source hashes are part of the recovery
identity. Reuse `verify_bundle`, `latest_checkpoint`, `provenance` and existing locks instead of
adding a second recovery framework.

The existing supported alternative, after all gates pass, is:

```bash
python transformers/run_sequence.py --models xlmr \
  --output /content/drive/MyDrive/dl-a4-ner-training-20261128/runs \
  --notebooks-dir /content/drive/MyDrive/dl-a4-ner-training-20261128/prepared-notebooks \
  --project dl-a4-ner
```

This alternative executes the whole XLM-R notebook: it verifies/reuses completed LR trials and
folds, resumes fold 2, then exports the three-fold ensemble. It does not submit to Kaggle by default.
Before using it, verify the prepared notebook hashes against the preserved launch plan and
reconstruct all saved run configs without training. Do not use the unprepared notebook's mutable
Hub revision or default Drive root. `prepare_remaining.py` is a migration preparation tool centered
on mDeBERTa, not a dedicated XLM-R recovery command; rerunning it blindly is unnecessary.

### Focused tests to run/add before execution

Existing tests cover partial-checkpoint selection, bundle corruption, completed-run reuse,
completed-stage restoration and a deterministic tiny CPU resume during stage 2. See
[`test_training_artifacts.py`](../tests/test_training_artifacts.py).

Add a focused **stage-1** interrupted-resume case to that existing test file: save a valid
checkpoint, leave a newer partial checkpoint, resume through `run_or_load`, and assert the selected
path, absolute-step continuity, unchanged scheduled total, restored observations and correct
transition into stage 2. Compare the resumed result with an uninterrupted deterministic CPU
fixture, including optimizer/scheduler/RNG behavior. This does not establish bitwise GPU identity.

Test the external adapter's refusal of a missing/changed checkpoint, changed data/config/packages
and a duplicate local writer; validate-only must never call training. Keep tests tiny/offline and
never point them at production Drive paths.

Example existing test-file command, in an already-provisioned compatible test environment:

```bash
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MPLBACKEND=Agg \
  python -m unittest discover -s tests -p 'test_training_artifacts.py' -v
```

These tests were inspected, **not rerun while drafting this document**.

### First resumed-progress gate

Start one GPU worker. Capture both VM-local and Drive logs; do not infer health only from the
queue's `running` JSON. Confirm actual Trainer state starts at step 1500 and advances beyond it;
the first new regular log should be around step 1525, not step 25. LR should continue its existing
decay from roughly `4.83e-6`, not restart warmup.

Require finite new loss, sensible LR, no sustained non-finite gradients and no disk/CUDA errors.
An occasional documented AMP overflow is not by itself failure; persistent overflow/non-finite
updates require diagnosis. Verify the next complete checkpoint at step 1750 after publication.
An in-progress directory without a valid manifest is not yet a successful save.

Monitor at checkpoint milestones and the stage transition, not by repeatedly interrupting the
kernel. A quiet Drive log is not proof of a stalled worker. If the runtime disappears, stop
claiming it is running and inspect the newest complete checkpoint in a fresh authorized session.
Do not automatically allocate replacement runtimes or change the recipe.

## E. Completion and recovery acceptance

Stage 1 must finish at its original target, publish a verified stage snapshot, then stage 2
must run four original epochs. Stage-2 step numbering starts over by design; stage-tagged histories
must keep both stages distinguishable.

Accept recovery only when:

- The final fold-2 `complete.json` verifies every required artifact, including weights and probabilities.
- Config, data identities, label order, FP16 provenance and fold exclusions remain correct.
- Histories retain pre-checkpoint observations and resumed progress without invented missing entries.
- The submission has exactly the original 477 IDs/order and valid location-string lists.
- Reloaded weights reproduce saved predictions on a fixed sample; compare float16 stored probabilities
  with a declared tolerance, not pretend they are full-precision values.
- CV, synthetic, Half-A/B and Gold26 metrics are finite and reported with their actual label provenance.
- Final artifacts are reopened and verified after Drive persistence, and the protected recovery copy
  remains intact. Do not treat a queue `passed` flag alone as completion.

Current `train_minutes` counts time spent in the resumed invocation; it does not include all
pre-interruption training. Report resumed wall time and the earlier known progress separately.
Do not rewrite it into an invented full-run duration.

No arbitrary F1 threshold is required to declare recovery successful. A valid continuation may
score differently from another fold. GPU RNG restoration is not a promise of bitwise reproducibility.

## F. Solo XLM-R submission

Use `03-xlmr-large-626046ae0a7c-lr1e-05-fold0`, the existing LR-selected checkpoint, for the first
solo submission. This is comparable to the earlier fold-0 mBERT/mDeBERTa submissions.
Do not select fold 1 because its Gold26 score is higher or wait for fold 2 to choose whichever
fold looks best on the public leaderboard.

Verify its full bundle and the exact exported CSV, freeze the checksum, and copy only the small
submission file to the laptop if needed. Obtain explicit submission approval, then use the Kaggle
CLI and record submission ID, description, checksum and actual public score separately.
Do not resubmit mBERT/mDeBERTa or upload an ensemble under the solo description.

Half B is teacher-labeled development data; Gold26 is small/report-only. Neither F1 is a promised
Kaggle score. A public leaderboard result is a limited assessment, not a new training target.

## G-H. Priority ensembles and teammate handoff

### First ensemble: three model families

Freeze initial membership to the submitted mBERT fold 0, submitted mDeBERTa fold 0 and selected
XLM-R large fold 0. Use the existing saved probabilities/submissions; no encoder retraining is needed.
The local [`export_ensemble_inputs.py`](export_ensemble_inputs.py) already produces checksum-verified,
pickle-free target-post probability snapshots. Existing snapshots cover mBERT/mDeBERTa and XLM-R
fold-0 trials; export new fold-1/fold-2 inputs only after their bundles verify.

**Do not average token rows across architectures.** mBERT, mDeBERTa and XLM-R tokenize differently;
`ner.predict.average_probs` correctly rejects different offsets. Identical array shapes do not
establish identical text, offsets or labels.

Start with a transparent baseline: per-post **exact decoded-location voting, two of three families**,
using the frozen existing decoder. Align by test ID and text hash, not file row position alone;
count each family's vote once. Exact-string agreement can lose recall when boundaries differ:
report that limitation rather than silently normalizing predictions into a new annotation policy.

A character-aligned probability ensemble is a later comparison, not implemented today. It needs
an explicit coverage/missing-token policy, whitespace handling, window deduplication and a BIO-aware
span decoder; averaging B probabilities across characters naively can break entity boundaries.
Reuse existing length-preserving `model_text`, offset handling and decoding rules. Keep any new
ensemble implementation outside the frozen training module during recovery.

### Second ensemble: XLM-R large plus the teammate model

Upstream model: [EvanD/xlm-roberta-base-ukrainian-ner-ukrner](https://huggingface.co/EvanD/xlm-roberta-base-ukrainian-ner-ukrner).
Its [model card](https://huggingface.co/EvanD/xlm-roberta-base-ukrainian-ner-ukrner/raw/main/README.md)
describes Ukrainian NER training; its
[config](https://huggingface.co/EvanD/xlm-roberta-base-ukrainian-ner-ukrner/raw/main/config.json)
has 12 layers and **nine BIO labels**, unlike our three-label location-only models.
Published upstream metrics are not comparable to this competition's F1.

Receive the teammate's **finished fine-tuned checkpoint**, not merely the upstream Hub URL.
Require checkpoint/tokenizer hashes, pinned upstream revision, final actual `id2label`,
training-data/fold provenance, settings, preprocessing/window policy, metrics, and 477 ID-aligned
predictions or token probabilities with offsets. Confirm assignment permission, upstream license
and external-data provenance before use; do not infer permission from public availability.

If the fine-tuned head still has nine labels, map probabilities by label name:

```text
P(B-LOC) = original B-LOC probability
P(I-LOC) = original I-LOC probability
P(non-LOC) = sum of O, PER, ORG and MISC probabilities
```

Do not renormalize only O/B-LOC/I-LOC and discard the other entity mass. The current three-column
`token_probs` implementation cannot ingest this head unchanged. If the teammate replaced the head,
inspect the actual final mapping rather than applying the upstream mapping blindly.

Even two XLM-R variants require verified tokenizer/text/offset compatibility before token averaging.
Otherwise use decoded-location agreement or a tested character adapter. For the pair, predeclare
two simple baselines: intersection (precision-oriented) and union (recall-oriented). Report the
Russian/mixed-language subset separately because the upstream specialization is Ukrainian and
the two models may have correlated errors.

### Evaluation limits and selection policy

Limit the initial heterogeneous pilot to **three prespecified recipes**: three-family majority,
two-model intersection and two-model union. Compare against the solo XLM-R baseline on the fixed
Half B and report Gold26 without tuning on it. Use source/synthetic held-out predictions only when
every contributing model excludes those exact rows/groups; a teammate trained on all source rows
does not supply valid fold-0 validation predictions.

Half B has already been used repeatedly for development, and its pseudo-labels may favor teacher
agreement. Do not call it a pristine holdout, tune unlimited weights/thresholds, or claim that
ensembling must improve true F1. Record paired disagreements, precision/recall, language/length
breakdowns and any label-provenance limitations. Preserve the literal competition metric unchanged.

Freeze each recipe and prediction checksum before Kaggle submission. Each ensemble submission is
a separately approved, clearly named experiment; do not adapt recipes repeatedly to public scores.
Further character-level methods or weight search need a separate bounded extension.

### Optional XLM-R fold averaging

After fold 2 completes, verify all three selected-LR bundles and use `ner.cv.export_fold_ensemble`
with exact text identities, label order and offsets. Different folds hold out different source
rows: do not average their source validation predictions as if all were out-of-fold for the same row.
The existing CV table reports fold means/std, not automatically a pooled OOF score.

For a later mixed-family ensemble, a three-fold XLM-R average counts as **one family input**.
Do not give XLM-R three votes against one mBERT and one mDeBERTa merely because it has more folds.

## Stop conditions and final handoff

Stop before execution for insufficient quota, incompatible packages/source/data, unexpected
checkpoint selection, missing protected recovery copy, duplicate writers or absent compute approval.
Stop a failed continuation explicitly; preserve valid files and inspect evidence before changing
batch sizes, precision, schedule or data. Do not silently fall back to a fresh run.

The execution handoff should contain the dry-run manifest, recovery-copy verification, source and
environment identity, launch command, new log paths, stage/step milestones, complete-bundle checks,
resumed-time accounting, solo submission receipt, frozen ensemble membership/recipes and teammate
compatibility findings. Keep credentials out of every artifact.

### Implementation sources

- [`ner/train.py`](../ner/train.py): `run_or_load`, `run`, `WeightedTokenTrainer`, recovery callbacks.
- [`ner/artifacts.py`](../ner/artifacts.py): provenance, `verify_bundle`, `latest_checkpoint`.
- [`ner/data.py`](../ner/data.py): fixed training/validation folds and deterministic row ordering.
- [`ner/runtime.py`](../ner/runtime.py): FP32 training parameters and recorded autocast precision.
- [`run_sequence.py`](run_sequence.py): worker isolation, same-runtime queue lock and status logs.
- [`prepare_remaining.py`](prepare_remaining.py): pinned notebooks and non-training config validation.
- [`ner/cv.py`](../ner/cv.py), [`ner/predict.py`](../ner/predict.py): same-tokenizer averaging and decoding.
- [Training guide](README.md), [migration record](MIGRATION_2026-11-28.md),
  [saved-results guide](results/2026-11-28/README.md).
