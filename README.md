# deep-learning-assignment4

Transformer encoders for the KSE location extraction competition: find the places mentioned in Ukrainian
and Russian Telegram posts. It's the same task as in Assignment 3, so the RNN results from there are our
baseline.

| What | CV F1 (sentences) | Public F1 |
| --- | ---: | ---: |
| Assignment 3, best BiLSTM-CRF with a character encoder | 0.896 | 0.59475 |
| XLM-R large, one fold | 0.8987 | 0.65568 |
| Final blend: XLM-R avg3 0.75 + mBERT CV3 0.25, whole-word snap | (no CV, see [Ensembles](#ensembles)) | 0.66768 |

The report follows the order of the assignment: architectures, data, metric, validation, experiments
with XLM-R base, the three final encoders, decoding, ensembles and what did not work. The
[submitted CSVs](submissions/README.md), [training guide](transformers/README.md) and
[result snapshots](transformers/results/README.md) hold the files and settings behind every number.

## Which Transformers we used and why

There are three main ways to build a Transformer. They use the same blocks (self-attention and a
feed-forward layer, repeated N times) but connect them differently.

![Encoder-only, encoder-decoder and decoder-only Transformers](figures/transformer_families.png)

- Encoder-only (BERT, mBERT, XLM-R, mDeBERTa). Every token sees every other token in both
  directions, and the model returns one vector per token. A small linear layer on top turns each vector
  into a label: `O` (not a place), `B-LOC` (first word of a place) or `I-LOC` (next word of the same
  place). That is exactly the NER task, so all our trained models are encoder-only.
- Encoder-decoder (the original 2017 Transformer, T5/mT5, BART/mBART). The encoder reads the post,
  and the decoder writes the answer as new text, one token at a time, looking at the encoder through
  cross-attention. We could ask it to write "Київ; Хрещатик", but it might write a form of the name that
  is not in the post, and the metric needs exact strings. We did not use this type.
- Decoder-only (GPT-style chat LLMs). Each token only sees the tokens before it, and the model
  predicts the next token. We did not train these, but we used LLMs of this kind as tools: Claude Opus
  5.5 wrote the pseudo-labels for the test posts, GLM 5.3 (through Distil Labs) and `gpt-6.1-terra`
  generated synthetic posts. The exact architecture of these commercial models is not fully public.

The assignment asks for BERT-like multilingual encoders that really support Ukrainian. In
[`00_tokenizers`](transformers/00_tokenizers.ipynb) we tokenized the same texts with six candidates
before using any GPU time. A model that splits Ukrainian words into many tiny pieces or `[UNK]` can't
learn place names well.

| Encoder | Vocabulary | Pieces per word, uk | Pieces per word, ru | Test words in 4+ pieces | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| XLM-R base / large | 250,002 | 1.65 | 1.61 | 5.7% | trained (base for experiments, large as the main model) |
| mDeBERTa-v3 | 250,101 | 2.07 | 1.93 | 4.4% | trained |
| mBERT | 119,547 | 2.08 | 1.93 | 17.4% | trained, as the oldest reference |
| ukr-RoBERTa | 52,000 | 1.80 | 2.46 | 4.3% | skipped: weak on Russian and smaller pre-training data |
| EuroBERT | 128,000 | 2.58 | 2.63 | 24.7% | skipped: Ukrainian is not among its pre-training languages |
| ruRoBERTa-large | 50,257 | 2.61 | 2.03 | 25.9% | skipped: Russian only, no token for "є" |

The three encoders we trained differ in size, vocabulary and pre-training:

![The three encoders we trained](figures/our_encoders.png)

mDeBERTa has two changes against BERT: attention looks at the content and the relative position of
tokens separately ("disentangled attention"), and it is pre-trained by spotting replaced tokens
(ELECTRA style), so it learns from every token instead of only the 15% masked ones. XLM-R large is the
same as XLM-R base but with 24 layers instead of 12 and hidden size 1024 instead of 768.

Inside, all three are a stack of the same encoder block. The figure shows the parts of each model with
the sizes from its config file on Hugging Face:

![Inside mBERT, XLM-R large and mDeBERTa-v3 base](figures/encoder_architectures.png)

Each block is attention, then a feed-forward layer, and both have a residual add and a LayerNorm after
them. The models differ in size and in how they know the word order. mBERT and XLM-R add a learned
position vector to every token at the input. mDeBERTa adds nothing at the input. Its attention layers
instead look up the distance between every pair of tokens in one shared table. On top of every model we
put the same small classifier that gives each token one of the three labels.

The whole path from a post to a list of places is the same for all three:

![From a Telegram post to a list of places](figures/ner_pipeline.png)

## Data insights

Most of the EDA is in the Assignment 3 report, so here we only repeat what matters for this part. The new
numbers are in [`eda.ipynb`](eda.ipynb).

We train on short labeled sentences (about 1M Ukrainian and 8M Russian) and get scored on 477 Telegram
posts. The posts are a different kind of text. They are about 3.5 times longer (395 characters on average
against 102-119), most of them have line breaks and emoji, and they mention more places. The 26 labeled
example posts also follow a different labeling style: 21.9% of their places include a word like "вулиця"
or "проспект", against 2-4% in the training data.

Transformers read text as tokens (pieces of words from their vocabulary) and take at most 512 of them.
So we counted XLM-R tokens:

| Texts | Count | Median | 95th percentile | Max | Over 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| training sentences, uk | 31,432 | 27 | 54 | 85 | 0 |
| training sentences, ru | 31,956 | 30 | 59 | 217 | 0 |
| test posts | 477 | 73 | 314 | 926 | 8 |

The sentences fit easily. 8 posts are longer than 512 tokens, and 39 posts need more than one window
of 256 tokens, so we split long posts into overlapping windows (see the pipeline above).

## Metric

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
So we strip punctuation from both ends of every predicted place before submission. Another edge case: a
post with no places gives no credit for predicting nothing, only a penalty for predicting something.

Besides F1 we look at precision and recall separately, F1 per language (90% of the posts are Ukrainian),
and recall on names that never appear in training. That was our weakest point in Assignment 3: the first
models found 76-87% of the names they had seen and about a quarter of the new ones.

As an alternative metric we would use partial-match F1, where a prediction gets credit for the words it
shares with the true place. If the label is "проспекті Івасюка" and we predict "Івасюка", the pair gets
0.67 (word-level F1 with precision 1 and recall 0.5) instead of 0. The test labels often include words
like "проспект" that our training labels don't, so many of our errors are border errors like this one,
and the official metric treats them as completely wrong. The leaderboard still ranks by the official
metric, so that's the one we use to choose models.

## Validation

### Folds and evaluation sets

We use the same 3 folds as in Assignment 3 ([`data/cv_rows.parquet`](data/README.md), 63,388 sentences).
In cross-validation (CV) the model for fold k trains on the other two folds and is tested on fold k, and
the CV score is the mean of the three. Copies of one sentence, and Russian sentences from one document,
always stay in one fold, otherwise the model could just remember them. With the same folds for every model,
RNN and Transformer scores can be compared directly. There is no time split because the data has no
dates.

Sentences alone are a poor stand-in for the posts (see the adversarial check below), so every
Transformer run is scored on five sets:

| Column | Texts | Labels from | Used for |
| --- | --- | --- | --- |
| `cv` | 21,129 held-out sentences of the fold | the original dataset | comparison with Assignment 3 |
| `synthetic` | 1,897 held-out synthetic posts (split by repost group) | the generator | checking the post style |
| `half_B` | 238 test posts, 314 places | Claude pseudo-labels; the generator never saw them | choosing recipes and learning rates |
| `half_A` | 239 test posts, 402 places | Claude pseudo-labels; shown to the generator as examples | second opinion |
| `gold26` | 26 example posts, 32 places | human labels from the competition | report only, too small to choose by |

None of the test posts is used as training data. `half_B` is still a development set and not an
untouched test, because we chose settings by it. The full explanation is in
[the evaluation-set reference](transformers/01_data_mix.ipynb#evaluation-sets-and-label-sources).

### How well CV follows the leaderboard

In Assignment 3 it didn't. We took the 14 submissions that had both scores and computed the Spearman rank
correlation: 1 means CV and the leaderboard put the models in the same order, 0 means no relation. It came
out 0.20, and -0.28 for the 12 CRF models without the two weak pilots. Neither number is significant. The
BiLSTM was second on CV and last on Kaggle. The full table is in [`eda.ipynb`](eda.ipynb).

We see a few reasons. CV tests on sentences and the leaderboard on posts, which look very different. The
test labels follow other rules, and since the metric only accepts exact strings, a border or case
difference costs the whole place. The CV scores of the 12 CRF models are within 0.019 of each other,
close to the 0.013 we got just from changing the random seed, so most of their order is noise. And the
public leaderboard uses only part of the 477 posts, so a few posts can move it. The two scores agree only
when a change helps on both kinds of text. The character encoder in Assignment 3 improved recall on new
names, and it raised both CV (0.891 to 0.896) and the leaderboard (0.589 to 0.595).

With Transformers the picture is better. The three fold-0 models come in the same order on CV and on the
leaderboard (XLM-R large 0.8987 / 0.65568, mDeBERTa 0.8954 / 0.63609, mBERT 0.8941 / 0.63436), but the CV
gaps are tiny. `half_B` separates the models more clearly, and for the fold averages it predicted the
leaderboard order correctly (mBERT CV3 0.8997 / 0.65367 against mDeBERTa CV3 0.8646 / 0.62908). Three or
four points can't give a meaningful correlation, so we only say that the order agreed.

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
doesn't promise a good score on posts. That's why we added training data that looks like posts.

## Feature engineering: new training data and labels

### Pseudo-labels for the test posts

We pseudo-labeled the 477 test posts with a strong LLM (approved by the instructor, see
[`pseudo_label/`](pseudo_label/pseudo_labeling.ipynb)). Five Claude Opus 5.5 agents labeled batches of
posts by [shared rules](pseudo_label/RULES.md), and we checked that every string occurs in its post. A
consistency pass fixed disagreements such as bare street names. On the 26 gold posts the teacher scored
0.8406 F1 before that pass and 0.8696 after it, but the pass was informed by the gold labels, so the
second number is not a blind check. The labeled posts were split into halves A and B (seed 42, reposts
kept together). We never train on them: they are the examples for the generator (A) and our development
set (B).

### Synthetic posts

Distil Labs (GLM 5.3 teacher) wrote new labeled posts using half A (239 posts) as examples. Half B was
never shown to the generator. The analysis is in [`synthetic/synthetic_data.ipynb`](synthetic/synthetic_data.ipynb).

- 6,079 generated posts. Their length (median 266 characters vs 264), line breaks, emoji, language mix and
  places per post are close to the test posts. No post copies a test post.
- We dropped 44 posts whose label had a different word ending than the text and 196 near-identical
  repeats. 5,839 posts are left, with character spans, in `synthetic/output/full1_clean.parquet`.
- Only 13% of the synthetic places appear in the training sentences, so the new data mostly adds unseen
  names. The generator likes two districts: "Деснянському районі" and "Дарницькому районі" each appear
  in about 8% of the posts.

The same XLM-R adversarial classifier
([`synthetic/synthetic_adversarial.ipynb`](synthetic/synthetic_adversarial.ipynb), grouped split, the
same 100 held-out test posts for both sources):

| Run | Training sentences vs test | Synthetic vs test |
| --- | ---: | ---: |
| raw, 256 tokens | 0.989 | 0.941 |
| masked, exactly 32 tokens | 0.933 | 0.907 |

The synthetic posts are closer to the test posts, mostly in format, but still easy to tell apart. They are
as far from half A as from half B (0.939 and 0.943), so the generator doesn't imitate its seeds. A 5-fold
out-of-fold score (fold AUC 0.956-0.975) ranks every synthetic post by how test-like it is. The least
test-like posts are long official announcements with lists of streets and addresses. We tried to use this
ranking as a filter in the data experiments below.

Before the Distil Labs run, a smaller pilot generated 50 posts with `gpt-6.1-terra` (45 Ukrainian, 5
Russian). On 50 posts the adversarial difference against the original sentences was inconclusive: both
95% intervals included zero (raw +0.1904 [-0.0262, +0.4467], masked -0.1233 [-0.3688, +0.1175]). The
details are in the [pilot report](generation_pilot/AUC_REPORT.md). We didn't train on these posts.

### Labels and inputs for the encoder

Code shared by all experiments is in [`ner/`](ner/).

- Character spans become BIO token labels through the tokenizer's offsets. Every piece of a word gets the
  word's label. Labeling only the first piece was 5 points worse (see notebook 02 below).
- Posts longer than 256 tokens are split into windows that overlap by 64 tokens, and a token seen twice
  gets the mean of its two predictions.
- Emoji are replaced by spaces of the same length before tokenization, so offsets still point into the
  original text.
- A check that turns the true labels into "perfect" predictions and scores them gives F1 1.0 on the posts
  for XLM-R, mDeBERTa and mBERT. On the sentences it gives 0.99, because a few Kaggle labels cut words in
  half.

## Experiment and logging setup

We use Hugging Face `Trainer` and log to W&B (project `dl-a4-ner`): losses, learning rate, gradient
norm, F1 on every evaluation set after every epoch, and the gradient norm of every layer every 50 steps
(the gradient-flow heatmaps). All final runs trained on a Colab Tesla T4. Every run saves its config,
history, probabilities on the test posts and submission, so ensembles and decoding changes need no
retraining. The [Colab training guide](transformers/README.md) covers Drive/W&B setup, recovery and the
GPU memory preflight.

| Notebook | What it decides |
| --- | --- |
| [`00_tokenizers`](transformers/00_tokenizers.ipynb) | which encoders can read Ukrainian |
| [`01_data_mix`](transformers/01_data_mix.ipynb) | Kaggle sentences, synthetic posts, mixes, two-stage training, adversarial filtering |
| [`02_optimization`](transformers/02_optimization.ipynb) | learning rate, schedules, optimizers, layer-wise lr decay, label smoothing, frozen embeddings, labels, window, batch, epochs |
| [`03_xlmr_large`](transformers/03_xlmr_large.ipynb), [`04_mdeberta`](transformers/04_mdeberta.ipynb), [`05_mbert`](transformers/05_mbert.ipynb) | each encoder with the best recipe: lr check, 3-fold CV, fold average |
| [`06_postprocessing`](transformers/06_postprocessing.ipynb) | threshold and entity merging on saved probabilities |
| [`07_cv3_submissions`](transformers/07_cv3_submissions.ipynb) | equal-weight fold averages and guarded Kaggle uploads |

Notebooks 03-07 are run on Colab and have no saved outputs in git. Their results are in
[`transformers/results/`](transformers/results/README.md).

## Experiments with XLM-R base

All experiments in notebooks 01 and 02 use XLM-R base and validation fold 0, so `cv` is one fold, not the
three-fold mean. We didn't submit these runs to Kaggle, so their public score is empty.

### What to train on (notebook 01)

Fixed for every run: AdamW, lr 3e-5 with linear decay and 10% warmup, 3 epochs, batch 32, 256-token
windows.

| Run | cv | synthetic | half_B | half_A | gold26 | Minutes | Public |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sentences only | 0.919 | 0.826 | 0.774 | 0.812 | 0.690 | 25 | - |
| synthetic only | 0.764 | 0.945 | 0.830 | 0.857 | 0.789 | 8 | - |
| 10k sentences + synthetic | 0.904 | 0.948 | 0.857 | 0.890 | 0.842 | 14 | - |
| all sentences + synthetic | 0.919 | 0.939 | 0.851 | 0.874 | 0.827 | 31 | - |
| all sentences + synthetic ×3 | 0.920 | 0.939 | 0.859 | 0.891 | 0.741 | 42 | - |
| two stages: sentences, then synthetic | 0.897 | 0.946 | 0.872 | 0.891 | 0.805 | 23 | - |
| 10k sentences + top 50% test-like synthetic | 0.906 | 0.944 | 0.858 | 0.887 | 0.779 | 11 | - |
| 10k sentences + synthetic weighted by test-likeness | 0.903 | 0.947 | 0.853 | 0.900 | 0.838 | 14 | - |

The model trained on sentences only scores 0.919 on held-out sentences but 0.774 on `half_B`. Most of
the gap is precision (0.69, against recall 0.88): it finds the places but adds many that the test
labeling doesn't count, or cuts them differently. The 3,900 synthetic posts of fold 0 alone already beat
all 42k sentences on `half_B`. Mixing both sources adds another 2-4 points, and the way of mixing matters
less than mixing at all.

Two stages (2 epochs on sentences, then 2 on synthetic posts at lr 2e-5) won on `half_B`. A paired
bootstrap over posts (5,000 resamples) put it ahead of each other mix in 78-92% of resamples, so the lead
is consistent but not certain (the 95% interval of each `half_B` score is about ±0.04). It costs 0.022 on
sentences, because the second stage moves the model to the post style and labeling rules. Filtering
synthetic posts by the adversarial score didn't help: half the posts means fewer distinct place names
(2,397 down to 1,409), and that cancels the gain in style.

![Single sources against a mix](figures/data_mix_curves.png)

With sentences only, the held-out loss on synthetic posts rises after epoch 2 (0.039 to 0.050) while `cv`
still goes up: the model overfits to the sentence domain.

![Two-stage training](figures/two_stage_curves.png)

In stage 2 the synthetic loss drops from 0.044 to 0.009, the sentence loss rises only a little (0.012 to
0.017), and `half_B` jumps from 0.80 to 0.87. It was still rising at the end, so notebook 02 tried a
longer stage 2.

### Optimizers, schedules and other settings (notebook 02)

The baseline is the two-stage run. Each run changes one setting. A changed learning rate is scaled in both
stages, so stage 2 always runs at 2/3 of stage 1. The last column is a paired bootstrap of `half_B`
against the baseline.

| Run | cv | half_B | half_A | Mean A+B | Δ half_B [95% CI] | Public |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| baseline (AdamW, lr 3e-5, linear, warmup 10%) | 0.893 | 0.858 | 0.887 | 0.872 | | - |
| same config in notebook 01 | 0.897 | 0.872 | 0.891 | 0.881 | +0.015 [-0.007, +0.036] | - |
| lr 1e-5 | 0.889 | 0.839 | 0.875 | 0.857 | -0.018 [-0.045, +0.009] | - |
| lr 5e-5 | 0.888 | 0.856 | 0.885 | 0.871 | -0.002 [-0.029, +0.025] | - |
| lr 1e-4 | 0.880 | 0.851 | 0.856 | 0.853 | -0.007 [-0.038, +0.022] | - |
| cosine schedule | 0.894 | 0.874 | 0.872 | 0.873 | +0.016 [-0.003, +0.036] | - |
| constant lr after warmup | 0.885 | 0.846 | 0.885 | 0.866 | -0.012 [-0.046, +0.021] | - |
| no warmup | 0.897 | 0.870 | 0.881 | 0.875 | +0.012 [-0.006, +0.029] | - |
| Adafactor (lr 5e-5) | 0.895 | 0.881 | 0.880 | 0.881 | +0.023 [-0.002, +0.049] | - |
| SGD with momentum (lr 5e-3) | 0.491 | 0.386 | 0.406 | 0.396 | -0.472 [-0.527, -0.418] | - |
| layer-wise lr decay 0.9 (lr 5e-5) | 0.885 | 0.867 | 0.887 | 0.877 | +0.009 [-0.013, +0.031] | - |
| label smoothing 0.1 | 0.887 | 0.870 | 0.882 | 0.876 | +0.013 [-0.007, +0.033] | - |
| frozen embeddings | 0.897 | 0.866 | 0.888 | 0.877 | +0.008 [-0.011, +0.029] | - |
| first sub-token labels only | 0.853 | 0.808 | 0.837 | 0.823 | -0.050 [-0.081, -0.019] | - |
| 128-token windows | 0.895 | 0.873 | 0.887 | 0.883 | +0.015 [-0.008, +0.040] | - |
| batch 16 | 0.897 | 0.857 | 0.881 | 0.869 | -0.001 [-0.029, +0.025] | - |
| stage 2 for 4 epochs | 0.889 | 0.879 | 0.889 | 0.884 | +0.022 [-0.003, +0.046] | - |

The baseline and the notebook 01 run have the same config and seed, but they disagree on 31 of the 238
posts and differ by 0.015 on `half_B`. Fine-tuning on a GPU isn't bit-for-bit reproducible, so anything
smaller than about ±0.015 is noise. Only two settings make a clear difference, and both are worse:

- SGD fails. Its training loss stays about 3 times higher than AdamW's, and the held-out sentence loss
  jumps from 0.03 to 0.12 when stage 2 starts. Its gradients aren't small (median 0.1-0.3 in every
  layer). The problem is that SGD gives every parameter the same step size, while gradient sizes differ a
  lot between layers and between frequent and rare tokens. Adam scales the step for each parameter.
- Labeling only the first sub-token costs 5 points. Our decoding uses the probabilities of all pieces
  of a word, so the other pieces need a training signal too.

![Optimizer group](figures/optimizer_curves.png)

The gradient-flow heatmaps show the log of the gradient norm of each layer (rows) over training steps
(columns). With AdamW every layer gets norms of about 1e-2 to 1e-1 for the whole run, nothing vanishes or
explodes, and the random head starts with the largest gradients (the reason for warmup). Dark vertical
stripes are batches with few places, where the loss is small.

![Gradient flow, AdamW baseline](figures/grad_flow_adamw_base.png)

![Gradient flow, SGD](figures/grad_flow_sgd.png)

Everything else is within the noise. Some trends still agree across the sets: 3e-5 is the best learning
rate, any decay to zero beats a constant rate, and frozen embeddings cost nothing and save 16% of the
time (20 instead of 24 minutes). Stage 2 for 4 epochs has the best mean over both halves, the highest
recall (26 missed places in `half_B` against 36) and the best `gold26` (0.865), and it follows from
notebook 01, where `half_B` was still rising. So that is the only change we kept. We didn't stack the
other small gains (Adafactor, cosine, 128-token windows), because each one alone is within the noise and
we didn't test whether they add up.

## The three encoders with the final recipe

### Chosen hyperparameters

The shared recipe is in [`ner/recipes.py`](ner/recipes.py). Each model notebook only changes what is
specific to the model.

| Setting | XLM-R large | mDeBERTa-v3 base | mBERT cased |
| --- | --- | --- | --- |
| Stage 1 | all Kaggle sentences of the other two folds, 2 epochs | same | same |
| Stage 2 | all synthetic posts of the other two folds, 4 epochs | same | same |
| Optimizer | AdamW, weight decay 0.01, gradient clipping 1.0 | same | same |
| Schedule | linear decay, 10% warmup, in each stage | same | same |
| Learning rate tried on fold 0 | 1e-5, 2e-5 | 3e-5, 5e-5 | 3e-5, 5e-5 |
| Learning rate chosen (by `half_B`) | 1e-5 | 3e-5 | 5e-5 |
| Stage 2 learning rate | 2/3 of stage 1 | 2/3 of stage 1 | 2/3 of stage 1 |
| Batch | 2 × 16 accumulation steps = 32, gradient checkpointing | 32 | 32 |
| Window | 256 tokens, overlap 64, all sub-tokens labeled | same | same |
| Precision, seed | fp16 on the T4, seed 42 | same | same |
| Time per fold | 222-233 min | 24-65 min | 24-96 min |

Large models are known to collapse (predict only `O`) with a too high learning rate, so XLM-R large got
lower values. DeBERTa usually prefers a slightly higher learning rate than RoBERTa, and 3e-5 to 5e-5 is
the BERT paper's range.

### Results of every run

| Run | cv | synthetic | half_B | half_A | gold26 | Minutes | Public |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XLM-R large, lr 1e-5, fold 0 | 0.8987 | 0.9375 | 0.8959 | 0.9199 | 0.8158 | 233 | 0.65568 |
| XLM-R large, lr 1e-5, fold 1 | 0.9084 | 0.9320 | 0.8946 | 0.9148 | 0.8421 | 226 | - |
| XLM-R large, lr 2e-5, fold 0 | 0.9028 | 0.9458 | 0.8924 | 0.9184 | 0.8267 | 222 | - |
| mDeBERTa, lr 3e-5, fold 0 | 0.8954 | 0.9433 | 0.8502 | 0.8923 | 0.8052 | 65 | 0.63609 |
| mDeBERTa, lr 3e-5, fold 1 | 0.8995 | 0.9316 | 0.8667 | 0.8886 | 0.7949 | 24 | - |
| mDeBERTa, lr 3e-5, fold 2 | 0.8995 | 0.9470 | 0.8602 | 0.8892 | 0.7733 | 42 | - |
| mDeBERTa, lr 5e-5, fold 0 | 0.8903 | 0.9405 | 0.8498 | 0.9054 | 0.8267 | 42 | - |
| mBERT, lr 3e-5, fold 0 | 0.8967 | 0.9411 | 0.8690 | 0.9091 | 0.8108 | 50 | - |
| mBERT, lr 5e-5, fold 0 | 0.8941 | 0.9467 | 0.8712 | 0.8952 | 0.8267 | 96 | 0.63436 |
| mBERT, lr 5e-5, fold 1 | 0.8917 | 0.9393 | 0.8719 | 0.8807 | 0.8052 | 70 | - |
| mBERT, lr 5e-5, fold 2 | 0.9075 | 0.9487 | 0.8653 | 0.8886 | 0.6944 | 24 | - |

| Model | CV mean (sentences) | Mean half_B | Public, one fold | Public, fold average |
| --- | ---: | ---: | ---: | ---: |
| XLM-R large | 0.9035 (2 folds) | 0.8952 | 0.65568 | 0.65960 (avg3, see below) |
| mDeBERTa-v3 base | 0.8981 ± 0.0024 | 0.8590 | 0.63609 | 0.62908 |
| mBERT cased | 0.8978 ± 0.0085 | 0.8694 | 0.63436 | 0.65367 |

Fold 2 of XLM-R large is incomplete, so its CV mean is over two folds. We didn't resume it, because that
would have cost another 2-3 hours of GPU time. The mDeBERTa learning-rate check favored 3e-5 by only
0.00045 on `half_B`, which is a tie.

XLM-R large is the best model on every post set. Against XLM-R base with the same recipe (notebook 02,
stage 2 for 4 epochs: `half_B` 0.879, 30 minutes) it gains about 0.017 on `half_B` for about 8 times the
training time. mBERT is weakest on CV but beats mDeBERTa on `half_B` and, after fold averaging, on the
leaderboard. `gold26` jumps around (0.6944 to 0.8421) between runs with almost the same `half_B`, so we
don't read much into it. Its precision is low (0.70 for XLM-R fold 0, recall 0.97): the gold labels list
fewer places than our models find.

![Final recipe, fold 0 of each encoder](figures/final_models_curves.png)

![Gradient flow, XLM-R large](figures/grad_flow_xlmr_large.png)

### Is the model adequate?

We think yes, with one clear limit.

- The training loss falls smoothly for all three models, without spikes and without collapse to `O`.
- In stage 2 the held-out synthetic loss falls and `half_B` rises for 3-4 epochs, then flattens
  (XLM-R large: 0.8969 after epoch 3, 0.8959 after epoch 4). So the last epoch doesn't overfit the posts.
- The held-out sentence loss rises during stage 2. This is the planned trade: the model moves from the
  sentence labeling style to the post style.
- The median gradient norm per layer of XLM-R large is between 0.028 (embeddings) and 0.156 (layer 10).
  The middle layers (8-12) get the largest ones, the top and bottom layers about 0.055, and nothing is
  zero or exploding.
- The leaderboard order of the three models matches CV and, for fold averages, `half_B`.

The limit is the gap between local and public scores: about 0.90 on `half_B` against 0.66 on the
leaderboard. `half_B` measures agreement with Claude's pseudo-labels, and the teacher itself only reached
0.84-0.87 on the 26 gold posts. The hidden labels probably follow rules that neither the teacher nor the
synthetic data fully copy (where a street name starts, which generic places count). Our models learned
the teacher's style well, and that style is not the same as the official labeling.

## Threshold and entity merging

The encoder gives P(O), P(B-LOC) and P(I-LOC) for every piece. Turning that into place strings takes three
decisions ([`ner/predict.py`](ner/predict.py)):

- The threshold. A piece belongs to a place when P(B) + P(I) is at least this value (0.5 is the plain
  argmax).
- The aggregation. We decide per piece (`token`), or once per word from the mean of its pieces (`mean`).
- The merging. `bio` starts a new place at a piece that looks like a beginning, and `io` joins all
  neighbouring place pieces.

Every model submission uses threshold 0.5, `token` aggregation and `bio` merging. We tested the other
options on saved probabilities, without retraining:

- Mean per word failed. It grouped «Києві» with its attached comma: scores of 0.998 and 0.000 averaged
  to 0.499, which dropped a real place at the 0.5 threshold. We never submitted it.
- Threshold 0.6 on XLM-R avg3 predicted fewer places (702 against 717), changed 26/477 posts and gave
  0.65950 against 0.65960. The threshold isn't a useful lever here.
- Whole-word snap was the biggest gain. With per-piece decisions one part of a word can pass the
  threshold while the rest doesn't, so we got fragments like «нецьк» from «Донецьк», «Чер» from
  «Черехінській», and «Протасового Я». [`ensembling/snap.py`](ensembling/snap.py) expands every span to
  full word boundaries (letters, digits, apostrophes and in-word hyphens), merges overlaps and strips edge
  punctuation. It changed 16 posts and added +0.00807 to XLM-R avg3.

The [`06_postprocessing`](transformers/06_postprocessing.ipynb) notebook holds a grid search over these
options (tune on half A, report on half B and gold). It has no saved outputs, and none of our
submissions uses a decoding chosen by that grid.

## Ensembles

All ensembles average saved per-piece probabilities, so there was no new training. We didn't use
stacking. When the models share a tokenizer (XLM-R runs, or folds of one model) the probabilities are
averaged piece by piece. Different tokenizers split words differently, so for those we spread the scores
onto characters, average them, and read them back onto XLM-R's pieces
([`ensembling/blend.py`](ensembling/blend.py)). Each submission was decoded once with pre-chosen
settings, and the threshold probe was the only leaderboard probe.

| Submission | What it is | half_A | half_B | gold26 | Public F1 | Kaggle ID |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| XLM-R large, fold 0 | one model, the baseline | 0.9199 | 0.8959 | 0.8158 | 0.65568 | 59106075 |
| mBERT CV3 | equal average of mBERT folds 0/1/2 | 0.8905 | 0.8997 | 0.8158 | 0.65367 | 59108413 |
| mDeBERTa CV3 | equal average of mDeBERTa folds 0/1/2 | 0.9045 | 0.8646 | 0.8158 | 0.62908 | 59108416 |
| XLM-R avg3 | equal average of three XLM-R runs | 0.9269 | 0.8946 | 0.8421 | 0.65960 | 59110528 |
| avg3, threshold 0.6 | same, higher threshold | 0.9196 | 0.8875 | 0.8378 | 0.65950 | 59112770 |
| `blend3fix` | equal character blend of XLM-R avg3, mBERT CV3, mDeBERTa CV3 | 0.9214 | 0.8956 | 0.8158 | 0.64856 | 59112545 |
| `avg3snap` | XLM-R avg3 + whole-word snap | 0.9366 | 0.8992 | 0.8421 | 0.66767 | 59114543 |
| `xlmr75mbert25` | 0.75 XLM-R avg3 + 0.25 mBERT CV3, then snap | 0.9352 | 0.9056 | 0.8312 | 0.66768 | 59116040 |

XLM-R avg3 combines lr 1e-5 folds 0 and 1 with lr 2e-5 fold 0, so it's a three-run average and not a
proper three-fold CV at one learning rate. Fold averaging helped mBERT (+0.01931 over its single fold) and
hurt mDeBERTa (-0.00701). The equal three-family blend lost 0.01104 against XLM-R avg3: the weaker
families added their own errors. Giving mBERT only 0.25 and then snapping changed 15 posts against
`avg3snap` and gained 0.00001, which is a tie.

We also considered the Assignment 3 RNNs for the ensemble (best public F1 about 0.595) and rejected them:
they are at least 0.03 below every Transformer submission.

We selected `xlmr75mbert25` (59116040) and `avg3snap` (59114543) as our final submissions. Code:
[`folds.py`](ensembling/folds.py) for same-model averages, [`blend.py`](ensembling/blend.py) for
character blends, [`snap.py`](ensembling/snap.py) for word snap, [`vote.py`](ensembling/vote.py) for a
2-of-3 vote (built as a fallback, not submitted), and [`kaggle.py`](ensembling/kaggle.py) for guarded
uploads.

## What did not work

| Idea | Result | Why we think it failed |
| --- | --- | --- |
| Training on Kaggle sentences only | `half_B` 0.774 against 0.872 for two stages | sentences have a different style and labeling rules |
| Keeping only test-like synthetic posts, or weighting by test-likeness | 0.858 / 0.853 against 0.857 | fewer distinct place names |
| SGD with momentum | `half_B` 0.386 | one step size for all parameters |
| Labels on the first sub-token only | -0.050 on `half_B` | decoding needs every piece trained |
| Layer-wise lr decay, label smoothing, Adafactor, cosine, 128-token windows | all within ±0.025 of the baseline | effects smaller than the seed noise |
| EuroBERT, ruRoBERTa-large | not trained | tokenizers split Ukrainian into too many pieces |
| `mean` aggregation per word | dropped places with attached punctuation | a comma piece pulled the word's mean under 0.5 |
| Threshold 0.6 | 0.65950 against 0.65960 | fewer places, same F1 |
| Equal blend of three model families | -0.01104 against XLM-R avg3 | weaker models added errors |
| mDeBERTa fold average | -0.00701 against its single fold | not clear; the difference is small |
| Removing «Україна» from predictions (a teammate's test) | better on `gold26`, about -0.02 public | `gold26` conventions don't transfer to the public set |
| `gpt-6.1-terra` synthetic pilot (50 posts) | adversarial result inconclusive | too few posts; replaced by the 5,839 Distil Labs posts |

## What we learned

- Training data that looks like the test posts mattered more than any optimizer setting: synthetic posts
  and two-stage training raised `half_B` from 0.774 to 0.872, while every optimizer change except the
  broken ones stayed within ±0.025.
- The bigger encoder with the best tokenizer for Ukrainian (XLM-R large) was the best single model, and
  averaging more runs of it helped. Mixing in weaker model families didn't give a meaningful improvement.
- How probabilities become place strings matters as much as a better model: whole-word snapping gave
  +0.008, about as much as averaging three XLM-R runs (+0.004).
- Compared with Assignment 3, the leaderboard score went from 0.59475 to 0.66768, while CV on sentences
  barely changed (0.896 against 0.8987). CV on sentences can't show the gains that matter for posts.
- Gold26 is only 26 posts, and its conventions don't transfer to the public set, so we never tuned on it.
