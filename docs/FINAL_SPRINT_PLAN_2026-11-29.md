# Final sprint plan: maximise the public leaderboard before the close

Written 29 November 2026, 17:50 local (UTC+2). The competition closes at **23:59 local (UTC+2)**.
Earlier context is in [COPILOT_HANDOFF.md](COPILOT_HANDOFF.md).

## Hard constraints

- **2 submissions are left in total** after T2 and T4. The limit is 10 per day; today's count resets after the close.
  Check with
  `uvx --offline --from kaggle --with six python -c "from kaggle.api.kaggle_api_extended import KaggleApi as K;a=K();a.authenticate();print(a.competition_get_submission_limits('kse-ua-location-extraction-2026'))"`
  before every upload. Every upload needs explicit user approval.
- **Last upload by 23:30 local.** After that, only the final selection in the Kaggle UI.
- No training, no GPU allocation and no fold2 resume (dropped: about 3h, untested resume, no GPU available).
- No weight, threshold or member tuning on Gold26 or public scores, except the one approved
  threshold probe (T4, shot 3). Gold26 conventions do not transfer: dropping «Україна» raised Gold26
  and lowered public by 0.02.
- Upload only through `ensembling.kaggle.submit(candidate, explicit=True)`, then `refresh(candidate)`.
  Never upload a CSV by hand and never resubmit after an ambiguous intent; reconcile it instead.
- Interpreter: `generation_pilot/artifacts/runtime/bin/python`. Do not touch `ner/`, `data/` or `xml_run/`.

## Standing

| Submission | Public F1 | ID |
| --- | ---: | --- |
| **XLM-R avg3** (lr1e-5 fold0, fold1 + lr2e-5 fold0, token-array mean) | **0.65960** | 59110528 |
| XLM-R avg3 threshold 0.6 (`xlmr3t06_t06`, token/BIO) | 0.65950 | 59112770 |
| XLM-R solo fold0 | 0.65568 | 59106075 |
| mBERT CV3 | 0.65367 | 59108413 |
| Equal-weight three-family character blend (`blend3fix_char`, token decoding) | 0.64856 | 59112545 |
| mDeBERTa CV3 | 0.62908 | 59108416 |
| Teammate uk-NER (EvanD) fold0 | 0.62780 | 59108072 |

We rank 6th; the leader has 0.71659. Our models agree with each other at ~0.89 set-F1 but score ~0.65
against the hidden labels, so the error is mostly systematic. Expect ensemble gains of 0.005-0.02,
not more.

### Progress

| Shot | Submission ID | Public F1 | Delta vs avg3 (0.65960) | Remaining quota |
| --- | --- | ---: | ---: | ---: |
| T2: approved `blend3fix_char`, uploaded 29 November at 18:25 local | 59112545 | 0.64856 | -0.01104 | 3 |
| T4 / shot 3: approved `xlmr3t06_t06`, threshold 0.6, uploaded 29 November at 18:30 local | 59112770 | 0.65950 | -0.00010 | 2 |
| Shot 4: approved `avg3snap_snapfix`, uploaded 29 November at 19:13 local | 59114543 | 0.66767 | +0.00807 | 1 |
| Shot 5 / LAST: approved `xlmr75mbert25_snap`, uploaded 29 November at 19:50 local | 59116040 | **0.66768** | +0.00808 | **0** |

Shot 5 was explicitly approved as the final upload: XLM-R avg3 **0.75**, first/reference
grid, plus mBERT CV3 **0.25**, character blend; **no mDeBERTa**. Frozen decoding is
`{"threshold": 0.5, "aggregation": "token", "merge": "bio"}`, followed by the exact
`prepare_snap` path used for `avg3snap_snapfix`. Re-preparing that reference reproduced
its full SHA-256 `ee1499a6e7dd663835af2a694c955b7d518dd5d473827e3eb07efb8bca05bed8`.
The blend publisher now optionally retains hash-protected `averaged.npz` with
`persist_probabilities=True` for downstream snapping; existing blend identities stay
unchanged by default. `prepare_snap(..., submission_description=...)` records an
optional human-readable description in the immutable identity, which the adapter uses
without removing SHA/candidate identifiers.

Candidate:
`transformers/artifacts/cv3-submissions/xlmr75mbert25_snap/xlmr75mbert25_snap_e2ad1286e5a3.csv`.
SHA-256: `e2ad1286e5a3c79f8c8a40da5c799a01373588dc0d1d365e7c53117b01cf1e5d`.
Exact Kaggle description:
`XLM-R avg3 0.75 + mBERT CV3 0.25 char blend, token thr0.5, whole-word snap sha256=e2ad1286e5a3c79f8c8a40da5c799a01373588dc0d1d365e7c53117b01cf1e5d candidate=3ee526c23f01957fb9a3bf55a2291fd03fa13f874fb4c09985fb23ae064c6b74`.

`verify_candidate` passed. The prior assessment reproduced: Gold26 **0.83116883**,
Half A **0.93516209**, Half B **0.90560000**, **711 entities**, **162 empty rows**,
and **15/477 posts changed** versus `avg3snap_snapfix`. All official IDs/order and
unique exact-original-text surfaces passed validation. The 15 changes follow;
unlisted entities are unchanged:

| Post | Original-text snippet | avg3snap_snapfix → final blend snap |
| --- | --- | --- |
| 13 | `4 Ту-95МС з аеродрому "Оленья"` | `аеродрому`, `"Оленья"` → `Оленья` |
| 42 | `біля муралу Привида Києва` | ∅ → `Києва` |
| 83 | `питання про Жилянську Непоп` | ∅ → `Жилянську` |
| 108 | `в парку “Прибережний”, що в затоці` | `парку “Прибережний”` → `парку “Прибережний` |
| 138 | `по Черехінській військовій базі` | `Черехінській` → ∅ |
| 190 | `на пл. Калiнiна (Майдан)` | `пл`, `Калiнiна` → `пл. Калiнiна` |
| 221 | `районного суду Київської області` | ∅ → `Київської` |
| 226 | `приїхали з Івано-Франківської області` | `Івано-Франківської` → `Івано-Франківської області` |
| 242 | `У парку «Центральний» з’явилося` | `парку «Центральний»` → `парку «Центральний` |
| 255 | `У Михайлівському соборі Києва` | ∅ → `соборі` |
| 263 | `вул.Валова 2В(м-нФора)` | `м-нФора` → ∅ |
| 340 | `Слава Україні!` | `Україні` → ∅ |
| 369 | `Київ: … У Сквирській громаді дівчину` | `Київ`, `Сквирській` → `Сквирській громаді` |
| 397 | `на Співочому полі … Згурівка купить` | `Співочому полі`, `Згурівка` → ∅ |
| 451 | `та Олександри Екстер` | ∅ → `Екстер` |

Quota API returned **1** immediately before upload. Exactly one
`ensembling.kaggle.submit(candidate, explicit=True)` call uploaded; there were no upload
retries. After a **50-second** wait, `refresh(candidate)` returned `complete`,
ID **59116040**, public **0.66768**: **+0.00001** versus best snapfix **0.66767**.
The post-upload quota API returned **0** (`numToday=10`, `numTotal=32`).
Receipt:
`transformers/artifacts/cv3-submissions/xlmr75mbert25_snap/kaggle/receipt.json`.
Full gate/change evidence and result:
`transformers/artifacts/cv3-submissions/xlmr75mbert25-gate.json` and
`transformers/artifacts/cv3-submissions/xlmr75mbert25-result.json`.
The four focused blend/snap/fold/adapter suites passed **46 tests**; focused Ruff passed.
No commit, training, GPU allocation or edits to `ner/`, `data/`, `xml_run/` or
`evaluation/` occurred. **Submission quota is exhausted; no further uploads.**

Shot 4 was explicitly approved and uploaded exactly once through the adapter.
`verify_candidate` and the CSV SHA-256
`ee1499a6e7dd663835af2a694c955b7d518dd5d473827e3eb07efb8bca05bed8`
passed before upload. After a 50-second wait, `refresh` returned `complete`,
public **0.66767**, ID **59114543**: **+0.00807** versus the previous best
**0.65960**, making snapfix the new best public submission.
Quota was **2** before upload and **1** afterward. The durable receipt is
`transformers/artifacts/cv3-submissions/avg3snap_snapfix/kaggle/receipt.json`.
The defective `avg3snap_snap/` was not uploaded; no upload retry occurred.

Both earlier individually approved uploads (T2 and T4) completed; their durable receipts are in
`transformers/artifacts/cv3-submissions/blend3fix_char/kaggle/receipt.json` and
`transformers/artifacts/cv3-submissions/xlmr3t06_t06/kaggle/receipt.json`.
At that point, XLM-R avg3 remained the best public submission and no other
candidate had been uploaded; shot 4 above supersedes that standing.

Shot 3 changes only the frozen avg3 threshold from 0.5 to the explicitly approved **0.6**;
aggregation remains `token`, merge remains `bio`, and the same `averaged.npz` is read.
The one-family blend at 0.5 first reproduced the baseline CSV byte-for-byte in memory
(no scratch candidate or `/tmp` writes). Direct decoding of the original arrays at 0.6
also exactly matches the blend's test and Gold26 predictions. `verify_candidate` and
the adapter's filename/description identity check passed.
Candidate: `transformers/artifacts/cv3-submissions/xlmr3t06_t06/xlmr3t06_t06_3b0c0cb0f863.csv`;
SHA-256: `3b0c0cb0f863b5c05ff0ce1ea657fdaebba737f91fb65dcedad81db0f84050b6`.
Gold26/Half-A/Half-B F1: **0.83783784 / 0.91959799 / 0.88745981** (report-only).
There are **702 entities and 166 empty rows**, versus avg3's 717 and 164;
**26/477 posts differ**, passing the nonidentical/at-most-60-post sanity gate.
Examples of baseline strings no longer predicted (some are resegmented, not entirely removed):

| Post | Text snippet | Dropped entity string |
| --- | --- | --- |
| 6 | «Псков бомбить Брянськ» | `Псков` |
| 13 | «4 Ту-95МС з аеродрому "Оленья". Напрямок на південь.» | `аеродром` |
| 13 | «4 Ту-95МС з аеродрому "Оленья". Напрямок на південь.» | `"Оленья"` |
| 26 | «будинку по вудиці Героїв Дніпра, 43» | `удиці Героїв Дніпра, 43` |
| 41 | «підрозділ утримував аеропорт "Донецьк"» | `нецьк` |

Quota was 3 immediately before the single upload and 2 afterward. After a 50-second
wait, `refresh` returned `complete`, public **0.65950**, ID **59112770**; no retry occurred.

Local family candidates, all verified and immutable, are under the ignored
`transformers/artifacts/cv3-submissions/`: `xlmr3_avg3/`, `mbert_cv3/`, `mdeberta_cv3/`.
Each has `averaged.npz` (splits `half_A`, `half_B`, `gold26`; keys `<split>_offsets/_probs/_indptr`)
in the row order of `ner.data.load_test_posts()` halves and `load_gold_sample()`.
Get them with `ensembling.folds.prepare(key, Path("transformers/results/2026-11-28/runs"), Path("transformers/artifacts/cv3-submissions"))`
for `key` in `xlmr3`, `mbert`, `mdeberta`; this re-verifies and reuses the existing directories.

### Whole-word snapping diagnostic (29 November, after shot 3)

Implemented in `ensembling/snap.py`, without changing `ner/`, inputs or scoring.
`decode_spans` reproduces frozen token/BIO decoding on all three saved splits;
snapping expands original offsets within letters/digits/apostrophes and hyphens
between letters, merges overlapping/touching spans and uses the existing edge stripper.
Discarded punctuation-only spans stay discarded (a predicted final dot must not
turn the preceding nonentity `тролейбуси` into an entity). No threshold or weights changed.

BIO diagnosis: threshold-decided labels contain **16 O→I transitions** across the
477 test rows: Half A **13 in 11 posts**, Half B **3 in 3 posts**.
Neither half has an initial I decision. These counts use P(B)+P(I) >= 0.5 and
B when P(B) >= P(I), not three-way argmax. The decoder starts a new span whenever
there is no active span, including I after O; this implicitly repairs I to B
in emitted spans, but does **not** enforce a CRF constraint on raw token decisions.
B only splits an active span at `_words` boundaries. Snapped spans are disjoint;
each emitted entity therefore has a legal B-start/I-continuation interpretation.

**Prepared and verified, not uploaded:** model key `avg3snap`, label `snapfix`,
CSV `transformers/artifacts/cv3-submissions/avg3snap_snapfix/avg3snap_snapfix_ee1499a6e7dd.csv`,
SHA-256 `ee1499a6e7dd663835af2a694c955b7d518dd5d473827e3eb07efb8bca05bed8`.
`verify_candidate`, Kaggle `_identity` (description `avg3snap SNAPFIX ...`),
immutable reuse and unchanged baseline file hashes all passed.
Reproduce with `prepare_snap("avg3snap", baseline, output_root, label="snapfix")`.

**Do not submit `avg3snap_snap/`:** the initial immutable diagnostic candidate
resurrected one punctuation-only discarded span as `тролейбуси` on post 162.
It was preserved rather than overwritten; `avg3snap_snapfix/` is the corrected candidate.

| Split | avg3 F1 | snapped F1 | Delta |
| --- | ---: | ---: | ---: |
| Gold26 | 0.84210526 | 0.84210526 | 0 |
| Half A | 0.92688971 | 0.93664596 | +0.00975625 |
| Half B | 0.89456869 | 0.89920000 | +0.00463131 |

**Gate passes:** 16/477 posts changed (limit 40); no split drops.
Entities **717 → 714**, empty rows **164 → 164**.
The full changed-row text and before/after entity lists are hash-protected in
`avg3snap_snapfix/diagnostics.json`. All changed entities are listed below;
unlisted entities remain unchanged:

| Post | Original-text snippet | Before → after |
| --- | --- | --- |
| 13 | `4 Ту-95МС з аеродрому "Оленья"` | `аеродром` → `аеродрому` |
| 26 | `будинку по вудиці Героїв Дніпра, 43` | `удиці Героїв Дніпра, 43` → `вудиці Героїв Дніпра, 43` |
| 41 | `підрозділ утримував аеропорт "Донецьк"` | `нецьк` → `Донецьк` |
| 70 | `хто насправді керує Києвом` | `Києв` → `Києвом` |
| 120 | `пригородные поезда Киев-Васильков-Киев` | `Киев`, `Васильков` → `Киев-Васильков-Киев` |
| 138 | `Атака в Пскові також йде по Черехінській військовій базі` | `Чер` → `Черехінській` |
| 158 | `піднявся у небо у 1910 році із Сирецького іподрому` | `Сир` → `Сирецького` |
| 212 | `палають старі крамарні Євбазу` | `Є` → `Євбазу` |
| 248 | `Життя🫶Оболонь` | `Оболон` → `Оболонь` |
| 263 | `вул.Валова 2В(м-нФора)` | `а` → `м-нФора` |
| 329 | `будинку на Жилянській Непоп і ко пропонують житло` | `Жилянській Не`, `п` → `Жилянській Непоп` |
| 344 | `захисту біорізноманіття Протасового Яру` | `Протасового Я` → `Протасового Яру` |
| 397 | `🔸Згурівка купить 7 “Мавіків”` | `гурівка` → `Згурівка` |
| 403 | `"Джуса" поховають на Аскольдовій могилі` | `і` → `могилі` |
| 432 | `території орнітологічного парку "Асканії-Нової"` | `сканії`, `Нової` → `Асканії-Нової` |
| 456 | `цього року росію та окупований Крим` | `рос` → `росію` |

Eyeball risks despite passing the gate: route names join across hyphens (post 120),
and snapping repairs false-positive fragments too (`м-нФора`, `Непоп`, `могилі`, `росію`).
The optional max-piece variant was not evaluated or published.
Requested pytest suites pass **48 tests and 17 subtests**; Ruff passes on both new files.
No upload, commit, training or GPU allocation occurred.

## How the blend works

The current ensembles average token-probability rows of one model family, which works because one
tokenizer produces identical pieces. Different families cut words differently (XLM-R `[Киє][ві]`,
mBERT `[Ки][єві]`), so `ensembling/blend.py` goes through characters instead:

1. Spread each family's P(place) = P(B)+P(I) and its B share P(B)/(P(B)+P(I)) onto the characters
   each token covers. Whitespace and emoji (after `model_text`) count as uncovered.
2. For every token of the reference family (XLM-R, the first member), each family contributes the mean
   P(place) over the covered characters and the B share at the first covered character.
3. Average with fixed weights over the families that cover the token, then rebuild
   `O = 1 - place`, `B = place * share`, `I = place * (1 - share)`.
4. The original candidate ran the unchanged `ner.predict.decode` on the XLM-R offsets with
   `{"threshold": 0.5, "aggregation": "mean", "merge": "bio"}`. The user chose `mean`: a word is a place
   when the mean of its pieces is at least 0.5. The diagnosis below explains why the
   corrected candidate instead uses `token`.

### Blend diagnosis (29 November, after preparation)

The original `blend3_char` candidate is immutable and **must not be submitted**.
Its low Half-A/B F1 (**0.82901554 / 0.81592040**) is caused by the requested
`aggregation="mean"`, not by cross-family projection. The unchanged decoder groups
touching punctuation with a word: on Half A row 14, `Києві` has blended P(place)
**0.99755883**, its following comma **0.00003898**, and their mean is **0.49879891**.
Thus all three families strongly predict the entity, but mean decoding drops it.
The minimal example `вечір у Києві,` reproduces this with one family alone.

Ranked hypotheses and one-variable probes:

| Hypothesis | Evidence | Verdict |
| --- | --- | --- |
| H1: offset, label-column or row mismatch | Every family's native saved-array decoding exactly matches its frozen test CSV (477 rows). Probabilities are finite and offsets are in bounds. mDeBERTa's leading spaces are already excluded from character coverage. | Not responsible |
| H2: mean instead of token decoding | XLM-R alone on its own grid: token Half-A/B **0.92688971 / 0.89456869**, mean **0.82894737 / 0.81270903**. Changing only blend3's aggregation to token restores **0.92137592 / 0.89556962**. | Confirmed |
| H3: B share, NaNs or weight renormalization | Independent P(place) calculation across **48,937** test reference tokens matches within **3.33e-16**; no nonfinite output rows or missing family coverage. Replacing only B share with XLM-R's still drops `Києві` under mean decoding. | Not responsible |
| H4: family projection loses native quality | Token-decoded mBERT-on-XLM-R Half-A/B F1 **0.89238210 / 0.89341693**, native agreement **0.98594848 / 0.98765432**. mDeBERTa-on-XLM-R F1 **0.90776699 / 0.86286595**, native agreement **0.99645809 / 0.97466468**. | Not responsible |

Pairwise token blends: XLM-R+mBERT Half-A/B **0.91945477 / 0.89523810**;
XLM-R+mDeBERTa **0.92459827 / 0.89763780**. Their mean-decoded counterparts
remain low (**0.82031250 / 0.81333333** and **0.81723238 / 0.82781457**).
These are diagnostics, not weight/member tuning.

**Configuration-only correction:** retain the equal thirds, threshold 0.5 and BIO merge;
use `aggregation="token"` to match all three frozen family decoders.
No `blend.py` arithmetic or `ner.predict` changes are needed.
Prepared, verified, **not uploaded**: `blend3fix_char`, CSV SHA-256
`5fddf6fea19335111f8d3ce474d1f1c34ab1fc9370e3e01d3ddd34d13532fe95`.
Gold26/Half-A/Half-B F1: **0.81578947 / 0.92137592 / 0.89556962**.
Test agreement with avg3 via `evaluation.metric.competition_f1`: **0.94263994**;
**47/477** posts differ. The original `blend3_char` files were hash-checked unchanged.
The original real-row reproduction passes with token decoding. Requested pytest
suites pass: **41 tests and 11 subtests**. `uvx ruff check ensembling tests` reports
**7 unrelated existing violations** in `test_remaining.py`, `test_sequence.py` and
`test_training_artifacts.py`; Ruff passes for `ensembling` and all four requested
test files. No source/test edits or throwaway script files were necessary.

Recommendation: **vote3 is the conservative next submission**, given its sound
entity-voting path and stronger Half-A/B checks; the fixed probability blend is now
technically valid, but neither has a measured public score. Local scores do not
establish which will transfer better. Any upload still requires user approval.

## Tasks

### T1. Validate the blend (deadline 18:40)

1. Add `tests/test_blend.py` with a few focused offline cases:
   - One family alone, `aggregation="token"`: the blend reproduces that family's input probabilities
     on its own offsets (to 1e-6) and its decoded strings exactly.
   - Two families with different splits of one word (e.g. `Києві` as `[Киє][ві]` and `[Ки][єві]`):
     the averaged P(place) equals the hand-computed character mean.
   - A token that a family does not cover falls back to the other families' weights.
2. Real-data self-check: `blend(texts, [xlmr3], [1.0])` with `aggregation="token"` must decode to
   exactly the submitted avg3 predictions (CSV hash `04fe36eb5eef80ce8dbcf17c8d497eac3fa6ec7474cf16c194826e673fb42f40`
   when written through `ner.evaluate.submission` in official order).
3. Cross-check: mBERT CV3 alone projected onto the XLM-R grid should agree with the mBERT CV3 CSV at
   set-F1 >= 0.95. Lower agreement means a projection bug; investigate before going on.
4. Run Ruff and the existing suites:
   `generation_pilot/artifacts/runtime/bin/python -m unittest discover -s tests -p 'test_*.py' -v`.

Stop and report if any check fails and the cause is not found by 19:30; then go to T3 instead.

### T2. Shot 2: three-family blend (target 19:00)

```python
from pathlib import Path
from ensembling.folds import prepare
from ensembling.blend import prepare_blend
S, O = Path("transformers/results/2026-11-28/runs"), Path("transformers/artifacts/cv3-submissions")
members = [prepare(k, S, O) for k in ("xlmr3", "mbert", "mdeberta")]
c = prepare_blend("blend3fix", members, [1/3, 1/3, 1/3], O,
                  decoding={"threshold": 0.5, "aggregation": "token", "merge": "bio"})
print(c.csv_path, c.sha256, c.manifest["metrics"])
```

Acceptance before upload: 477 rows in official order, exact-substring unique locations (checked by
`_validate_csv`), Half A/B within about 0.02 of avg3 (bug check only, not a selection rule).
Then, with user approval: `submit(c, explicit=True)`, wait about 45 s, `refresh(c)`.
Record the ID and score here and in `transformers/results/2026-11-29/README.md`.

### T3. Fallback: entity vote (only if T1/T2 fail by 19:30)

Majority vote over location strings: keep a string predicted for a row by at least 2 of
XLM-R avg3, mBERT CV3 and mDeBERTa CV3. Compare normalised strings with
`evaluation.metric.published_normalize`, but output the original text substring (from the XLM-R
prediction when present). Validate with `ensembling.folds._validate_csv`, publish as an immutable
candidate the same way as `prepare_blend` and upload through the adapter.

Insurance implementation: `ensembling.vote.prepare_vote("vote3", members, O)` takes exactly one
verified candidate each from `xlmr3`, `mbert`, and `mdeberta` (input order is immaterial).
It counts each normalized entity once per family, retains the first surface in XLM-R/mBERT/mDeBERTa
preference order, and preserves member entity ordering and the existing submission serialization.
Test votes use the frozen CSVs; Gold26 votes decode each family's saved arrays with its unchanged
decoder. The immutable `vote3_vote` candidate includes metrics, predictions and agreement diagnostics.
Prepared and verified locally, **not submitted**: CSV SHA-256
`14051a4c4350c7d423fd0b2a4ef2a207609bed45a2fa1b128b280688f7924e4d`;
Half-A/B F1 **0.93052109 / 0.90967742**, Gold26 F1 **0.81578947** (report-only).
Test agreement with avg3 is **0.95024527** normalized set-F1; **48/477** posts differ.

### T4. Shot 3: threshold probe (after the shot 2 score)

The original 0.4 proposal was superseded by explicit user approval for **0.6** on XLM-R avg3.
Completed via the same publish, validate and upload path; see Progress for the result.

### T5. Shot 4: reserve (decide at about 22:30)

Use it for a fix or for the direction T4 points to (for example the blend at the better threshold).
Keep it unused if nothing is clearly justified.

### T6. Final selection (user, before the close)

In the Kaggle UI, select two submissions: the best public score and the most diverse strong
ensemble (for example avg3 and blend3). Do not rely on automatic selection.

### T7. Record (after the close)

Add the shots, IDs and scores to the root `README.md` and `transformers/results/2026-11-29/README.md`.
Make granular commits only if asked, without Copilot attribution.

## Timeline

| Local time | Milestone |
| --- | --- |
| 18:40 | T1 checks pass |
| 19:00 | Shot 2 uploaded |
| 19:30 | Go/no-go: fall back to T3 if the blend is not working |
| 21:00 | Shot 3 uploaded |
| 22:30 | Decide on shot 4 |
| 23:30 | Last upload |
| before 23:59 | User selects final submissions |
