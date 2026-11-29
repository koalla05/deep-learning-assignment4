# Kaggle submissions

We kept the exact CSVs uploaded to
[KSE UA Location Extraction 2026](https://www.kaggle.com/competitions/kse-ua-location-extraction-2026).
Each file has 477 rows in official test order. We selected the last two snapped
predictions as our final submissions.

| File | Kaggle ID | Public F1 | How it was made |
| --- | --- | ---: | --- |
| [mbert_single_fold0.csv](mbert_single_fold0.csv) | 59057824 | 0.63436 | mBERT cased, LR 5e-5, fold 0. |
| [mdeberta_single_fold0.csv](mdeberta_single_fold0.csv) | 59057837 | 0.63609 | mDeBERTa v3 base, LR 3e-5, fold 0. |
| [xlmr_large_single_fold0.csv](xlmr_large_single_fold0.csv) | 59106075 | 0.65568 | XLM-R large, LR 1e-5, fold 0. |
| [mbert_cv3.csv](mbert_cv3.csv) | 59108413 | 0.65367 | Equal probability average of mBERT folds 0/1/2. |
| [mdeberta_cv3.csv](mdeberta_cv3.csv) | 59108416 | 0.62908 | Equal probability average of mDeBERTa folds 0/1/2. |
| [xlmr3_avg3.csv](xlmr3_avg3.csv) | 59110528 | 0.65960 | Equal average of three completed XLM-R runs. |
| [blend3fix_char.csv](blend3fix_char.csv) | 59112545 | 0.64856 | Equal character-level blend of XLM-R avg3, mBERT CV3 and mDeBERTa CV3. |
| [xlmr3t06_t06.csv](xlmr3t06_t06.csv) | 59112770 | 0.65950 | XLM-R avg3 decoded at threshold 0.6. |
| [avg3snap_snapfix.csv](avg3snap_snapfix.csv) | 59114543 | 0.66767 | XLM-R avg3 with whole-word snapping. |
| [xlmr75mbert25_snap.csv](xlmr75mbert25_snap.csv) | 59116040 | 0.66768 | 0.75 XLM-R avg3 / 0.25 mBERT CV3 character blend, then snapping. |

## How they were produced

All files came from saved test probabilities; we did not retrain models or rerun
inference for these submissions. The solo files were copied from completed runs.

[`ensembling/folds.py`](../ensembling/folds.py) averages folds within each family,
then decodes once. [`07_cv3_submissions.ipynb`](../transformers/07_cv3_submissions.ipynb)
uses the same entry point. XLM-R avg3 combines LR 1e-5 folds 0 and 1 with LR 2e-5
fold 0; it is not three-fold CV at one learning rate.

Different tokenizers need character alignment, implemented in
[`ensembling/blend.py`](../ensembling/blend.py). We used `token` aggregation:
`mean` grouped words with attached punctuation and dropped places such as «Києві,».
Raising the XLM-R threshold from 0.5 to 0.6 made no useful difference
(0.65960 → 0.65950).

[`ensembling/snap.py`](../ensembling/snap.py) expands predicted fragments such as
«нецьк» to whole words, then merges overlaps and strips edge punctuation. An
`I` after an `O` starts a new entity. Our final blend uses 0.75 XLM-R / 0.25 mBERT,
followed by this same snapping step.

From the repository root, with the training dependencies installed (as a script,
run it with `PYTHONPATH=.`). We reran this into an empty folder and got all seven
ensemble CSVs back byte for byte:

```python
from pathlib import Path
from ensembling.folds import prepare
from ensembling.blend import prepare_blend
from ensembling.snap import prepare_snap

snapshots = Path("transformers/results/2026-11-28/runs")
output = Path("transformers/artifacts/cv3-submissions")
xlmr, mbert, mdeberta = [prepare(k, snapshots, output)
                        for k in ("xlmr3", "mbert", "mdeberta")]
decoding = {"threshold": 0.5, "aggregation": "token", "merge": "bio"}
blend3 = prepare_blend("blend3fix", [xlmr, mbert, mdeberta], [1/3]*3,
                       output, decoding=decoding)
threshold = prepare_blend("xlmr3t06", [xlmr], [1.0], output,
                          decoding={**decoding, "threshold": 0.6}, label="t06")
snapped = prepare_snap("avg3snap", xlmr, output, label="snapfix")
blend = prepare_blend("xlmr75mbert25", [xlmr, mbert], [0.75, 0.25],
                      output, decoding=decoding, persist_probabilities=True)
final = prepare_snap(
    "xlmr75mbert25", blend, output,
    submission_description="XLM-R avg3 0.75 + mBERT CV3 0.25 char blend, token thr0.5, whole-word snap",
)
```

These calls prepare or verify immutable candidates without contacting Kaggle.
Uploads used [`ensembling/kaggle.py`](../ensembling/kaggle.py), which validates
candidate hashes, records upload intent and receipts, and prevents blind retries.
The example deliberately contains no upload call.

We verified each copied CSV against its receipt's SHA-256 and checked byte identity
with the original upload file. `official.csv` in candidate folders contains test
texts, not predictions, so it is not the comparison file.
[SHA256SUMS](SHA256SUMS) records the hashes of the copies.
