# deep-learning-assignment4

Transformer encoders for the KSE location extraction competition: find the places mentioned in Ukrainian
and Russian Telegram posts. It's the same task as in Assignment 3.

The [repository structure plan](docs/REPOSITORY_STRUCTURE_PLAN.md) proposes clearer navigation,
results and artifact locations, and records readiness for the mBERT/mDeBERTa three-fold submissions.
It does not move existing files or change the recovery-sensitive training paths.

## EDA and metric analysis

Most of the EDA is in the Assignment 3 report, so here we only repeat what matters for this part. The new
numbers are in [`eda.ipynb`](eda.ipynb).

We train on short labeled sentences (about 1M Ukrainian and 8M Russian) and get scored on 477 Telegram
posts. The posts are a different kind of text. They are about 3.5 times longer (395 characters on average
against 102-119), most of them have line breaks and emoji, and they mention more places. The 26 labeled
example posts also follow a different labeling style: 21.9% of their places include a word like "вулиця"
or "проспект", against 2-4% in the training data.

XLM-RoBERTa reads text as tokens, pieces of words from its vocabulary, and takes at most 512 of them. So we
counted tokens:

| Texts | Count | Median | 95th percentile | Max | Over 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| training sentences, uk | 31,432 | 27 | 54 | 85 | 0 |
| training sentences, ru | 31,956 | 30 | 59 | 217 | 0 |
| test posts | 477 | 73 | 314 | 926 | 8 |

128 tokens are enough for training. The 8 longest posts don't fit, so at prediction time we have to split
long posts into overlapping chunks.

### Metric

For every post Kaggle compares the set of predicted places with the true set, and counts matches, extra
places and missed places over the whole test set. F1 combines precision (how many of our predictions are
right) and recall (how many of the true places we found). Before comparing, the scorer lowercases the
strings and drops digits and one-letter words, so "м. Київ" matches "Київ". Our copy is in
[`evaluation/metric.py`](evaluation/metric.py).

The metric fits the task because it scores the final list of places, so any model and any postprocessing
can be compared with it. The problem is how strict it is. If the label is "Гоголівська" and we predict
"вулиці Гоголівська", we get one extra and one missed place, with nothing for the shared word. "Києві" and
"Київ" are different places. Posts with many places weigh more than short ones, and a real place that the
annotator forgot counts against us.

The biggest edge case is punctuation. The cleaning is supposed to remove it, but the regex on the
evaluation page is missing an `f` before the string, so commas, `!`, `?` and dashes stay. We tested it:
our best Assignment 3 file scored 0.59475, and the same file with `!` added to every name scored 0.00000.
Another one: a post with no places gives no credit for predicting nothing, only a penalty for predicting
something.

Besides F1 we look at precision and recall separately, F1 per language (90% of the posts are Ukrainian),
and recall on names that never appear in training. That was our weakest point in Assignment 3: the first
models found 76-87% of the names they had seen and about a quarter of the new ones. We also score the 26
labeled posts, but they are too few to pick a model with.

As an alternative metric we would use partial-match F1, where a prediction gets credit for the words it
shares with the true place. If the label is "проспекті Івасюка" and we predict "Івасюка", the pair gets
0.67 (word-level F1 with precision 1 and recall 0.5) instead of 0. The test labels often include words
like "проспект" that our training labels don't, so many of our errors are border errors like this one,
and the official metric treats them as completely wrong. The leaderboard still ranks by the official
metric, so that's the one we use to choose models.

## Validation

We use the same 3 folds as in Assignment 3 ([`data/cv_rows.parquet`](data/README.md), 63,388 sentences).
In cross-validation (CV) the model for fold k trains on the other two folds and is tested on fold k, and
the CV score is the mean of the three. Copies of one sentence, and Russian sentences from one document,
always stay in one fold, otherwise the model could just remember them. With the same folds for every model,
RNN and Transformer scores can be compared directly, and an ensemble gets an honest CV score too. There is
no time split because the data has no dates. A validation set of real posts would be better, but we only
have 26 labeled ones, and labeling test posts by hand is against the rules.

For every experiment we write down the CV score, the F1 on the 26 labeled posts and the public leaderboard
score. The newer Transformer experiments select recipes and learning rates on teacher-labeled `half_B`,
which is a development set rather than an untouched test. The 26 gold posts and leaderboard remain
report-only. Before you submit, strip punctuation from both ends of every predicted place (see the
metric section).

### How well CV follows the leaderboard

In Assignment 3 it didn't. We took the 14 submissions that had both scores and computed the Spearman rank
correlation: 1 means CV and the leaderboard put the models in the same order, 0 means no relation. It came
out 0.20, and -0.28 for the 12 CRF models without the two weak pilots. Neither number is significant. The
BiLSTM was second on CV and last on Kaggle. The full table is in [`eda.ipynb`](eda.ipynb).

We see a few reasons. CV tests on sentences and the leaderboard on posts, which look very different (see
below). The test labels follow other rules, and since the metric only accepts exact strings, a border or
case difference costs the whole place. The CV scores of the 12 CRF models are within 0.019 of each other,
close to the 0.013 we got just from changing the random seed, so most of their order is noise. And the
public leaderboard uses only part of the 477 posts, so a few posts can move it. The two scores agree only
when a change helps on both kinds of text. The character encoder in Assignment 3 improved recall on new
names, and it raised both CV (0.891 to 0.896) and the leaderboard (0.589 to 0.595).

### Adversarial validation

To check how different the posts are, we trained a classifier to tell training sentences from test posts
and measured ROC AUC on texts it didn't see. AUC near 0.5 means it can't tell them apart, 1.0 means it
always can. As the assignment asks, the classifier is the same model as the main task, `xlm-roberta-base`.
The setup is in [`adversarial_validation.ipynb`](adversarial_validation.ipynb).

| Run | Held-out texts | AUC |
| --- | ---: | ---: |
| raw text | 287 | 0.992 |
| no links, emoji or line breaks, every text cut to 32 tokens | 150 | 0.972 |

The second run hides format and length, and the model still gets 0.97, so the difference is in the content
itself. The Assignment 3 BiLSTM got 0.94 and 0.84 in the same two settings. A good CV score on sentences
doesn't promise a good score on posts, and that's why we report the leaderboard score next to CV for every
experiment.

### Synthetic training-data pilot

We generated 50 Telegram-style posts with `gpt-6.1-terra` at high reasoning and reviewed their text and
location spans with a separate parent agent. There are 45 Ukrainian and 5 Russian posts, with a median
length of 277 characters against 264 in the test set. Human label review is still pending, and the
generated texts stay local rather than entering the source CV data.

We then trained four fresh XLM-R classifiers: original source versus test posts and generated posts
versus the same test posts, each on raw and controlled text. Both arms use the same source-class counts
and language mix. Parent groups, generation families and target repost groups stay on one side of the
fit/evaluation split. Settings follow the earlier notebook: two epochs, learning rate 2e-5, batch size
16 and seed 42. This is an exploratory check of 50 posts, separate from the larger planned pilot.

| Condition | Original source AUC | Generated AUC | Difference, original minus generated (95% group-bootstrap interval) |
| --- | ---: | ---: | --- |
| Raw, at most 256 tokens | 0.9479 | 0.7574 | +0.1904 [−0.0262, +0.4467] |
| Masked, exactly 32 tokens | 0.7312 | 0.8545 | −0.1233 [−0.3688, +0.1175] |

The raw classifier has a harder time distinguishing generated posts from test posts, but the controlled
comparison goes the other way. Both difference intervals include zero, so the result is inconclusive.
Only 10 generated posts were held out, or 8 after filtering for 32 tokens, and they form just 5
dependency groups. These scores do not establish better location extraction. They also cannot be
compared directly with the earlier 0.992/0.972 results, which used many more source sentences and a
different split.

The [full report](generation_pilot/AUC_REPORT.md) includes sample counts, uncertainty and limitations;
the [committed results summary](generation_pilot/results/auc_050_seed42.json) preserves the measured
scores and configuration without raw text. The notebook and
[pilot runner](generation_pilot/run_adversarial.py) share
[one classifier implementation](evaluation/domain_classifier.py).

### Synthetic posts from Distil Labs (6,000-post run)

We pseudo-labeled the 477 test posts with a strong LLM (approved by the instructor, see
[`pseudo_label/`](pseudo_label/pseudo_labeling.ipynb)), and Distil Labs (GLM 5.3 teacher) wrote new labeled
posts using seed half A (239 posts) as examples. Half B was never shown to the generator, so we use it to
check that a model doesn't just memorize the seeds. The analysis is in
[`synthetic/synthetic_data.ipynb`](synthetic/synthetic_data.ipynb).

- 6,079 generated posts. Their length (median 266 characters vs 264), line breaks, emoji, language mix and
  places per post are close to the test posts. No post copies a test post.
- We dropped 44 posts whose label had a different word ending than the text and 196 near-identical
  repeats. **5,839 posts** are left, with character spans, in `synthetic/output/full1_clean.parquet`.
- Only 13% of the synthetic places appear in the training sentences, so the new data mostly adds unseen
  names. The generator likes two districts: "Деснянському районі" and "Дарницькому районі" each appear
  in about 8% of the posts.

Adversarial check with the same XLM-R classifier
([`synthetic/synthetic_adversarial.ipynb`](synthetic/synthetic_adversarial.ipynb), run on Colab, grouped
split, the same 100 held-out test posts for both sources):

| Run | Training sentences vs test | Synthetic vs test |
| --- | ---: | ---: |
| raw, 256 tokens | 0.989 | 0.941 |
| masked, exactly 32 tokens | 0.933 | 0.907 |

The synthetic posts are closer to test, mostly in format, but still easy to tell apart. They are as far
from half A as from half B (0.939 and 0.943), so the generator doesn't imitate its seeds. A 5-fold
out-of-fold score (fold AUC 0.956-0.975) ranks every synthetic post by how test-like it is. The least
test-like posts are long official announcements with lists of streets and addresses. The classifier
prefers short posts with few places, so keeping only the top half would also cut the distinct places from
2,397 to 1,409. We treat the cut as a training hyperparameter (all, top 75%, top 50%, or sample weights)
and choose it by the NER score on half B, the 26 labeled posts and the leaderboard.

## Transformer encoders

Code shared by all experiments is in [`ner/`](ner/). The notebooks in [`transformers/`](transformers/)
are short: a config per run and the result tables and plots.

The [evaluation-set reference](transformers/01_data_mix.ipynb#evaluation-sets-and-label-sources) explains
A/B (`half_A`/`half_B`), `gold26`, the label sources and which scores are used for model selection.

The [Colab training guide](transformers/README.md) covers Drive/W&B setup, durable model and prediction
exports, recovery and the XLM-R memory preflight. The [readiness review](transformers/COLAB_READINESS.md)
records the original findings and implementation status. Full-sized runs still need a Colab GPU check.

| Notebook | What it decides |
| --- | --- |
| [`00_tokenizers`](transformers/00_tokenizers.ipynb) | which encoders can read Ukrainian (tokens per word, `[UNK]`, і/ї/є/ґ) |
| [`01_data_mix`](transformers/01_data_mix.ipynb) | Kaggle sentences, synthetic posts, mixes, two-stage training, adversarial filtering |
| [`02_optimization`](transformers/02_optimization.ipynb) | learning rate, schedules, AdamW / Adafactor / SGD, layer-wise lr decay, label smoothing, frozen embeddings, first-sub-token labels, window length, batch, epochs |
| [`03_xlmr_large`](transformers/03_xlmr_large.ipynb), [`04_mdeberta`](transformers/04_mdeberta.ipynb), [`05_mbert`](transformers/05_mbert.ipynb) | each encoder with the best recipe: lr check, 3-fold CV, fold ensemble |
| [`06_postprocessing`](transformers/06_postprocessing.ipynb) | threshold and entity merging on saved probabilities |
| [`07_cv3_submissions`](transformers/07_cv3_submissions.ipynb) | verified equal-weight fold averages; prepare-only by default, explicit Kaggle upload |

How it works:

- **Labels.** Character spans become BIO token labels through the tokenizer's offsets. Posts longer than
  256 tokens are split into windows that overlap by 64 tokens, and a token seen twice gets the mean of its
  two predictions. Emoji are replaced by spaces of the same length before tokenization, so offsets still
  point into the original text. A check that turns the true labels into "perfect" predictions and scores
  them gives F1 1.0 on the posts for XLM-R, mDeBERTa and mBERT. On the sentences it gives 0.99, because a
  few Kaggle labels cut words in half.
- **Validation.** Fold k of the Kaggle sentences and of the synthetic posts (split by repost group) is
  never trained on by the fold-k model. Every run reports F1 on the held-out sentences (`cv`, comparable
  with Assignment 3), the held-out synthetic posts, test half B (pseudo-labels; the generator never saw
  these posts; the main score), half A and the 26 gold posts. The public leaderboard score goes into
  [`transformers/leaderboard.csv`](transformers/leaderboard.csv) by hand.
- **Logging.** Hugging Face `Trainer` with W&B (project `dl-a4-ner`): losses, learning rate, gradient
  norm, F1 after every epoch, and the gradient norm of every layer (the gradient-flow heatmaps).
- **Shared recipe.** [`ner/recipes.py`](ner/recipes.py) holds the current best data and optimization
  settings, updated after notebooks 01 and 02, so teammates running the model notebooks in parallel use
  the same recipe.
- **Colab.** Notebooks 03–05 fetch a selected repository revision, connect Drive and W&B, preserve
  weights and inference bundles, and resume verified recovery checkpoints. `NER_SMOKE=1` uses separate
  Drive folders. A full-window GPU memory preflight still runs before the reduced smoke experiments.

## Submission results - 29 November 2026

Actual Kaggle public F1, compared with the completed single-fold XLM-R large prediction:

| Model | Prediction | Public F1 | Difference vs XLM-R | Submission |
| --- | --- | ---: | ---: | --- |
| XLM-R large | Single checkpoint, fold 0 | **0.65568** | — | 59106075 |
| mBERT cased | Equal-weight probability average, folds 0/1/2 | **0.65367** | −0.00201 | 59108413 |
| mDeBERTa v3 base | Equal-weight probability average, folds 0/1/2 | **0.62908** | −0.02660 | 59108416 |

mBERT averaging improved on its own single-fold result (0.63436) by **0.01931**, nearly
matching XLM-R. mDeBERTa averaging fell **0.00701** below its single-fold result (0.63609).
Single-fold XLM-R remains best; these leaderboard differences do not establish statistical
significance. The ensembles combine folds within each model, not different model families.

We reused saved probabilities, averaged equally and decoded once without tuning or retraining.
Both submissions completed; [receipts, metrics and prediction checksums](transformers/results/2026-11-29/README.md)
are preserved. XLM-R's incomplete fold 2 was not resumed or used in an ensemble.
Later combinations and decoding fixes improved on these results; see [Ensembles](#ensembles).

## Ensembles

An ensemble combines predictions from several trained models. All ensembles here reuse saved
per-token probabilities (scores for pieces of words); there was **no new training**. Each submission
was decoded once into place names with pre-chosen settings, without leaderboard tuning except for
one threshold probe. All scores below are **competition public F1**.

| Submission | Public F1 | Submission ID | What it is |
| --- | ---: | --- | --- |
| XLM-R large, single fold 0 | **0.65568** | 59106075 | The single-model baseline. |
| XLM-R avg3 | **0.65960** | 59110528 | Equal-weight average of three XLM-R runs. |
| avg3, threshold 0.6 probe | **0.65950** | 59112770 | Same average, requiring a higher score to predict a place. |
| Three-family character blend (`blend3fix`) | **0.64856** | 59112545 | Equal weights for XLM-R avg3, mBERT CV3 and mDeBERTa CV3. |
| avg3 + whole-word snap (`avg3snap`) | **0.66767** | 59114543 | Expands avg3's predicted fragments to complete words. |
| XLM-R 0.75 + mBERT 0.25 + snap (`xlmr75mbert25`) | **0.66768** | 59116040 | Character blend of XLM-R avg3 and mBERT CV3, then whole-word snap. |

The earlier three-fold averages were mBERT CV3 **0.65367** and mDeBERTa CV3 **0.62908**
(see the previous section).

**Same-model average.** avg3 combines learning rate 1e-5, folds 0 and 1, with learning rate
2e-5, fold 0. All three use the same tokenizer, so their probabilities are averaged piece by piece.
The threshold 0.6 probe predicted fewer places (**702 vs 717**) but left F1 almost unchanged:
the threshold was not a useful lever here.

**Different-model blend.** Different tokenizers split words differently, so we spread the scores
onto characters, average them, and read them back onto XLM-R's pieces. The equal three-family blend
lost **0.01104** versus avg3: the weaker families added their own errors.

Its first attempt used a "mean per word" rule and was **never submitted**. That rule grouped
«Києві» with its attached comma: scores of 0.998 and 0.000 averaged to 0.499, dropping a real place
at the 0.5 threshold. Switching to a decision for each piece fixed that decoding error.

**Whole-word snap.** With per-piece decisions, one part of a word can pass the 0.5 threshold
while the rest does not. We saw fragments like «нецьк» from «Донецьк», «Чер» from «Черехінській»,
and «Протасового Я». Snap expands every predicted span to full word boundaries, including letters,
digits, apostrophes and in-word hyphens, then merges overlaps. It changed **16 posts** and gave
the biggest single gain: **+0.00807** (about **+0.0081**) over avg3.

The 75% XLM-R / 25% mBERT blend with snap changed **15 posts** compared with avg3snap.
It scored highest, but only by **0.00001**: effectively a tie, with gains and losses cancelling out.

### What we learned

- Averaging more runs of the strongest model helped.
- Mixing in weaker model families did not give a meaningful improvement.
- Fixing how predictions become place names, especially word snapping, gave the largest gain.
- The threshold probe was flat; raising it did not improve the public score.
- Gold26 is only 26 hand-labelled posts, and its conventions do not transfer to the public set.
  A teammate's removal of «Україна» improved Gold26 but lowered public F1 by about **0.02**,
  so we did not tune on it.

We also rejected the Assignment 3 RNNs (best public F1 about **0.595**) and resuming XLM-R's
incomplete fold 2 (another **2–3 hours of GPU time**); neither was used in these ensembles.

**Recommended final selection:** `xlmr75mbert25` (**59116040**) and `avg3snap` (**59114543**).
The user still selects these two final submissions in the Kaggle UI.

Code: [`folds.py`](ensembling/folds.py) for same-model averages,
[`blend.py`](ensembling/blend.py) for character blends, [`snap.py`](ensembling/snap.py) for word snap,
[`vote.py`](ensembling/vote.py) for a 2-of-3 vote (built as a fallback, not submitted), and
[`kaggle.py`](ensembling/kaggle.py) for guarded uploads.
