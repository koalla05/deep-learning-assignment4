# Synthetic-data pilot

We generated 50 posts with `gpt-6.1-terra` at high reasoning, from 61 attempts including
superseded drafts, and ran four exploratory XLM-R fits. We checked the drafts,
spans and provenance; human location-label review is still pending.
Generated-versus-target AUC is 0.7574 raw and 0.8545 controlled. Both
paired difference intervals include zero, so the comparison is inconclusive.

Start with the [AUC report](AUC_REPORT.md) and
[committed results summary](results/auc_050_seed42.json). The generated posts,
full manifests, model cache and predictions are local under ignored `artifacts/`.
Their links in the batch reports work only in the checkout containing those files.

## Objective

We wanted to test whether generated Telegram-style posts were harder to distinguish
from competition posts than the original source sentences. This is a distribution
check, not evidence of better location extraction.

## Sources and workflow

- [Source index](sources/README.md): original data, notebooks, metric and split policy.
- [Generation style](GENERATION_STYLE.md) and [examples](EXAMPLES.md): the spec we used for generation.
- [First batch](PREVIEW_REPORT.md) and [second batch](SECOND_BATCH_REPORT.md): generation history.
- [AUC report](AUC_REPORT.md): completed exploratory comparison and uncertainty.

Synthetic supervision and aggregate target-text adaptation were allowed for this work.
We used location-first generation throughout, rather than the originally planned mix
of generation and source-sentence assembly. A second human reviewer was not available,
so these posts stayed out of the extraction training data. Assignment 3 links require
its sibling checkout.

We protected source fold 0 and used only folds 1 and 2 for generation resources.
Parent groups and generation families stayed within a single domain fit/evaluation pool.
The larger comparison would require at least 400 accepted posts, seeds 42, 43 and 44,
and independent review; the 50-post experiment below is exploratory.

## Code and validation

`prepare_preview.py` freezes the initial source/target assignments and resource bank.
`preview_tools.py` assembles authored placeholder drafts and exports pending reviews;
it does not call a generation model. `audit_preview.py` checks spans, provenance and
overlap. `run_adversarial.py` prepares and runs the paired classifier experiment,
using shared training/preprocessing from `evaluation/domain_classifier.py`.

Install [requirements-adversarial.txt](requirements-adversarial.txt) into a separate
Python environment, then run tests from the repository root:

```sh
MPLBACKEND=Agg python -m unittest discover -s generation_pilot -p 'test_*.py' -v
```

The [AUC report](AUC_REPORT.md#artifacts-and-reproduction) explains reproduction
and which local input artifacts must be present. No model fitting is needed to
check the committed result summary or run the unit tests.

## Original experiment limits

- At most 1,000 total generation candidates, including rejected candidates
  and pilot batches. No unlimited retries.
- Aim for 600-800 accepted posts.
- No competition submissions, extractor training, external scraping, or uploads.
- At most 12 XLM-R domain-classifier fits in the primary protocol.
- Keep generated data, checkpoints, and predictions local and ignored by Git.

The examples in this folder explain the spec, not training examples. We stopped at
50 posts. The evaluation holdout has now been observed, so another recipe would need
a separate evaluation rather than reuse these scores as fresh evidence.
