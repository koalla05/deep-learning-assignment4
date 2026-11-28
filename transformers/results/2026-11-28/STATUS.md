# Training status at 21:57 UTC, 28 November 2026

The secondary account's training session is healthy at this check. Its training kernel reports
`busy`; the XLM-R log was modified at 21:57:10 UTC, 41 seconds before the metadata check.
The queue records mDeBERTa as `passed` and XLM-R as `running`. The downloaded XLM-R log has no
traceback, runtime exception, out-of-memory error or filesystem error. This is a point-in-time check,
not a guarantee that the remainder will finish without interruption.

## Progress and estimate

mBERT completed earlier and mDeBERTa has finished its remaining folds. XLM-R large completed both
fold-0 learning-rate trials. Half-B development F1 selected **1e-5** (0.89589905) over **2e-5**
(0.89240506). These are teacher-label agreement scores, not Kaggle leaderboard scores.

XLM-R is now on selected-LR fold 1, stage 1. The downloaded log reached **761/2,642 steps**.
Its recent checkpoint save temporarily inflated tqdm's instantaneous time estimate; optimizer steps
resumed afterwards. Fold 1's post-training stage and all of fold 2 remain, followed by final exports.

The completed trials took approximately 2.94–3.04 hours for stage 1 and 42–47 minutes for stage 2,
plus model loading, final evaluation and exports. Allow **roughly 7–8 more hours** from this check,
or approximately **07:00–08:00 Kyiv time on 29 November**. This is an extrapolation at the observed T4
speed. Drive delays, runtime lifetime and compute-unit availability can change it; the account's
remaining compute balance was not verified in this check.

## Preserved results

The adjacent run snapshots contain only completed runs and their original exported predictions.
Every copied run file was checked against the original completion manifest. Small metadata was
downloaded through the file API; no model weights were downloaded and no code was sent to the
training kernel. The full bundles remain on Drive.

Actual solo-model Kaggle public scores are **0.63436 for mBERT** and **0.63609 for mDeBERTa**;
see `kaggle-submissions.json` and the per-run `kaggle/` records for submission IDs and hashes.
No XLM-R Kaggle score has been obtained at this check. The queue's final fold-averaging/export work
does not submit anything to Kaggle automatically; the existing Kaggle submissions each use one model.
