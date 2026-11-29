# Second generation batch: 30 more posts

This is the generation-stage report. The requested exploratory comparison was
subsequently completed and is recorded in [AUC_REPORT.md](AUC_REPORT.md).

We generated and checked 30 more posts, bringing the collection to 50 distinct
posts from 61 total generation attempts, including 11 superseded drafts across
both batches. We stopped generation here before the exploratory AUC assessment.

## Files

- [All 50 posts, highlighted](artifacts/combined_050/REVIEW.md).
- [Combined CSV](artifacts/combined_050/review.csv), with `text`, `locations`,
  `loc_markers`, candidate IDs, language, genre, pool, and review status.
- [Combined JSONL](artifacts/combined_050/candidates.jsonl), including lineage,
  placeholder drafts, Unicode assembly maps, and per-post parent-review notes.
- [Combined provenance and accounting](artifacts/combined_050/provenance.json).
- [New 30 posts only](artifacts/preview_002/REVIEW.md).
- [Audit of all 50](artifacts/preview_002/audit_checks.json).

We used `gpt-6.1-terra` at high reasoning and checked every new full text, all
location occurrences, every negative post and the three corrected drafts.
Human review remains pending; we do not label these posts human-accepted or gold.

## Counts and checks

The new batch has 27 Ukrainian and three Russian posts, 24 fit and six evaluation
posts, and all six genres. Combined totals are 45 Ukrainian / five Russian and
40 fit / ten evaluation. The combined median is 277 characters; 76% contain a
line break and 58% contain emoji. Seven posts have no annotated locations.

The three editorial replacements addressed a repeated lost-item topic, Ukrainian
euphony, and a near-duplicate transit caption across domain pools. Original drafts
and pre-correction outputs remain preserved. This is an editorial pass under the
same recipe, not a new recipe tuned against AUC. We had not yet observed an AUC.

All spans reconstruct their exact intended strings. Surface resources remain
traceable to folds 1 and 2; no parent group contributes more than three posts
across both batches. The original batch and frozen target/source manifests remain
unchanged. Four focused assembly tests pass. The new batch is still location-first;
this 50-post collection does not complete the larger plan's balanced-stream pilot.

## Relation to the AUC assessment

We did not train a classifier or measure a score during generation. With only ten
synthetic evaluation posts, the later AUC assessment is exploratory. It is below
the larger comparison's minimum of 400 accepted posts and cannot establish that
comparison's success rule.

The classifier uses text only. We kept source, target and generation-family groups
fixed, used the same target evaluation groups in both arms and matched source-class
counts. We recorded the protocol before fitting. Target repost review and human
label review remain pending for the larger comparison.

Generated artifacts remain local and ignored by Git. No submission, extractor
training, new target-profile tuning, model download, or dependency installation
was performed.
