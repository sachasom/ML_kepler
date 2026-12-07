# AI Audit – "Catch & Correct" Report

At least 4 concrete, substantive flaws in AI-generated ML logic (at least 1 per
student), with root-cause analysis and a verified fix. Examples: fitting a
scaler/imputer before the split, accuracy on an imbalanced target, leaking
`koi_score` / `koi_pdisposition`, unchecked statistical assumptions,
hallucinated APIs.

---

## Entry template

### A-XX – <short title>
- **Author:** <student>
- **Date:** YYYY-MM-DD
- **Related prompt:** P-XX (see PROMPT_LOG.md)
- **File / version:** <path, commit hash before → after>

**What the AI produced:**
```python
...
```
**Why it is wrong (root cause):** <...>

**Fix:**
```python
...
```
**Verification:** <metric before/after, test, check performed>

---

## Logged flaws

### A-01 - Missing-value indicator crashes silently during cross-validation

- **Author:** Nils Demougeot
- **Date:** 2026-11-30
- **Related prompt:** P-03 (see PROMPT_LOG.md)
- **File / version:** `src/preprocessing.py`, `make_preprocessor()` (not committed yet)

**What the AI produced:**

```python
if add_indicator:
    steps.append(("missing", MissingIndicator(), features))
```

**Why it is wrong (root cause):** `MissingIndicator` raises an error by default
(`error_on_new=True`) when a column has missing values at transform time but had
none at fit time. `koi_kepmag` has a single missing value in the whole dataset.
In cross-validation, when this row falls in the scoring fold and not in the
training folds, the transform fails. `GridSearchCV` does not stop: it only
prints a "Scoring failed" warning and sets the score of that fold to `nan`.
The comparison "with vs without indicators" was therefore based on broken
folds, and the code looked like it had run normally.

**Fix:**

```python
if add_indicator:
    # error_on_new=False: koi_kepmag has a single NaN, which can land in a
    # validation fold while the training folds have none
    steps.append(("missing", MissingIndicator(error_on_new=False), features))
```

**Verification:** notebook 02 re-executed end to end: no "Scoring failed"
warning anymore, every fold is scored. CV macro-F1 of the logistic regression:
0.647 without indicators, 0.658 with indicators. Lesson: read the warnings
of a search, a `nan` score does not stop the run.

---

### A-02 - Notebook rebuild overwrote the data dictionary

- **Author:** Nils Demougeot
- **Date:** 2026-11-30
- **Related prompt:** P-02 (see PROMPT_LOG.md)
- **File / version:** `notebooks/01_data_exploration.ipynb` (not committed yet)

**What the AI produced:** a script that rebuilds notebook 01 and re-inserts the
data dictionary cell, found with:

```python
dictionary = next(c.source for c in old.cells
                  if c.cell_type == "markdown" and "Data dictionary" in c.source)
```

**Why it is wrong (root cause):** the first rebuild added an introduction cell
that lists the sections, including "2. Data dictionary". When the script was
run a second time, the first cell matching "Data dictionary" was this
introduction, so the introduction was copied in place of the dictionary. The
dictionary (with our own edits) disappeared. Since only a markdown cell was
affected, the notebook still executed without any error, so nothing signalled
the problem.

**Fix:** the dictionary was restored from the copy saved before the rebuild,
and the cell is now matched by its own content (`"### 1. Identifiers"`), which
cannot appear anywhere else.

**Verification:** the restored cell was compared with the backup (identical,
including our edits) and the section order 1 to 13 was checked. Lesson: a
notebook that runs without errors can still have lost content; review the
diff of AI edits, not only the execution.

---

### A-03 - 10 missing-value indicators that hold only 2 pieces of information

- **Author:** Edgar Merceron
- **Date:** 2026-11-30
- **Related prompt:** P-05 (see PROMPT_LOG.md); the code comes from P-03
- **File / version:** `src/preprocessing.py`, `make_preprocessor(add_indicator=True)`,
  used in notebook 02 (section 7) and in the AutoML of notebook 03 (commit `f456f78`)

**What the AI produced:**

```python
if add_indicator:
    steps.append(("missing", MissingIndicator(error_on_new=False), features))
```

**Why it is wrong (root cause):** `MissingIndicator` adds one 0/1 column for
every feature that has missing values, so 10 columns here. But the 8 columns
of the transit fit (`koi_depth`, `koi_model_snr`, `koi_impact`, `koi_prad`,
`koi_teq`, `koi_steff`, `koi_slogg`, `koi_srad`) are always missing together,
on the same 269 training rows: 8 of the 10 indicators are identical copies of
the same column. The `koi_kepmag` indicator covers a single row (and is the one
that caused the crash of A-01). The 10 columns hold only 2 pieces of
information: "no transit fit" and "no TCE". The AI used the default behaviour
of the library without checking how the values are missing (in blocks, not
one by one). Consequences: 8 perfectly correlated inputs, a logistic regression
that splits its weight between the 8 copies (unreadable coefficients), and a
result in notebook 03 ("indicators kept by 4 models out of 6") that does not
say which information actually helps.

**Fix:** one indicator per block, applied in the shared pipeline:

```python
# src/config.py
INDICATOR_COLUMNS = ["koi_prad", "koi_tce_plnt_num"]   # no transit fit, no TCE

# src/preprocessing.py, make_preprocessor()
if add_indicator:
    steps.append(("missing", MissingIndicator(features="all"), config.INDICATOR_COLUMNS))
```

**Verification:** notebook 02b, training set only, same 5 folds, logistic
regression of notebook 02:

- the 8 fit columns: 269 rows with at least one missing, 269 with all 8
  missing, so they always go together;
- 0.656 +/- 0.013 with the 10 indicators and with the 2 indicators
  (difference at most 0.001 per fold), against 0.647 with the median alone
  (2 indicators better on 5/5 folds);
- the new `make_preprocessor(add_indicator=True)` gives the same score (0.656).

Same score with 2 columns instead of 10. Notebooks 02, 02b and 03 were
re-executed with the new version: the baselines do not change, and the AutoML
ranking and best model stay the same (gradient boosting, validation macro-F1
0.720). With `features="all"`, the `koi_kepmag` indicator that caused A-01 no
longer exists.

---

### A-04 - EDA run on the whole dataset, test rows included

- **Author:** Edgar Merceron
- **Date:** 2026-11-30
- **Related prompt:** P-02 (code produced in step 5, flaw raised by Nils when
  reviewing it), left open in P-03
- **File / version:** `notebooks/01_data_exploration.ipynb` (commit `f456f78`)

**What the AI produced:**

```python
df = pd.read_csv(config.DATA_RAW)   # 9,564 rows: train, validation and test
...
pd.crosstab(df["n_koi_on_star"].clip(upper=4), df[TARGET], normalize="index")
```

Every analysis of the EDA, including the ones that look at the target, used
`df`, the whole file.

**Why it is wrong (root cause):** the test set must stay unseen until the final
evaluation, and so must the validation set while we take decisions. Several
column decisions of the EDA were taken by looking at the link with the target:
keep the outliers (95 to 99% of them are false positives), add
`n_koi_on_star`, drop `ra`, `dec` and `koi_tce_delivname`. These analyses
included the 30% of rows that later became the validation and test sets, so
the decisions had already "seen" their labels and the final test score could
be optimistic. No fitted value was reused by the models (imputation and scaling
are fitted inside the Pipeline), so this is not a preprocessing leak, but the
choice of the inputs depended on the test rows. The AI followed the usual order
"explore the dataset, then split" without applying the rule "the test set stays
untouched" to the EDA, and our prompt (P-02, step 5) did not say which rows to
use.

**Fix:** the data is split first in notebook 01, with the same function and
seed as the models, and every analysis uses the training set only:

```python
full = pd.read_csv(config.DATA_RAW)
df, val, test = split_data(full)   # stratified 70/15/15, seed 42
df = df.copy()                     # all the analyses below: training set only
```

Only the checks that never look at the target use the whole file: duplicates (a
duplicate shared by train and test would itself be a leak) and the number of
KOIs per star (it counts rows of the catalogue, like `src/data.py`).

**Verification:**

- The training set of notebook 01 contains exactly the same 6,694 rows as the
  one used by the models (`split_data(load_data())`, same `rowid`).
- Notebook 01 re-executed without errors; every number of the text updated.
- All decisions stay the same. Main numbers, whole file → training set:
  KOIs larger than 30 Earth radii 95.0% → 94.8% false positives; transits
  deeper than 10% 99.3% → 99.4%; Spearman(`koi_teq`, `koi_insol`) 1.00 → 1.00;
  3 KOIs on the same star 70.2% → 72.9% confirmed; at least one flag set
  97.9% → 97.7% of the false positives.
- The 13 inputs do not change, so notebooks 02, 02b and 03 (which already used
  the training set only) and all model scores stay the same.

---

### A-05 - Scores reported without uncertainty, and a "noise threshold" instead of a test

- **Author:** Sacha Sommier
- **Date:** 2026-11-30
- **Related prompt:** P-03 (code of `scores()`); conclusions reused in P-04
- **File / version:** `src/evaluation.py`, `scores()` (commit `f456f78`), used
  in notebooks 02 and 03; texts of notebook 02 (section 9) and notebook 03
  (sections 3 and 8). Fix not committed yet.

**What the AI produced:**

```python
def scores(model, X, y):
    """Macro-F1 and balanced accuracy of a fitted model on (X, y)."""
    pred = model.predict(X)
    return {
        "macro_f1": round(f1_score(y, pred, average="macro", zero_division=0), 3),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 3),
    }
```

and, to decide whether two scores differ, a fixed rule written in the
notebooks:

> "Differences of 0.01 to 0.02 between two models are within the noise (the
> scores vary by about 0.01 between CV folds)." (notebook 02)
>
> "A gap below 0.02 between two models should not be read as a real
> difference." (notebook 03, risks)

**Why it is wrong (root cause):**

1. Every validation score was a single number, with no interval. The project
   brief explicitly requires reporting uncertainty / confidence intervals, and
   our main claim ("+0.09 over the baseline, above the +0.05 goal") was based
   on one draw of 1,435 rows.
2. The "noise" was measured with the wrong quantity. The standard deviation
   between CV folds (about 0.01) describes how the score moves when the
   *training rows* change. The uncertainty of a validation score comes from
   the *evaluated rows*, and the bootstrap shows it is larger: about +/-0.025
   for a single score (e.g. baseline 0.627 [0.601, 0.652]).
3. A fixed threshold is not a test, and here it is wrong in both directions.
   For one score the noise is larger than 0.02. But two models scored on the
   same rows share most of that noise, so their *difference* is known much
   more precisely than each score. Comparing two separate intervals (or a
   threshold) ignores this pairing. With the AI's rule, gradient boosting vs
   random forest (gap 0.022, intervals that overlap) would have been called
   "noise", while the paired test shows the gap is positive on 99.35% of the
   draws.

The AI computed what was asked (macro-F1 and balanced accuracy) but not the
statistical question behind every comparison we make ("is this gap larger
than chance?"), and it filled that gap with a rule of thumb that sounded
reasonable.

**Fix:** the evaluation module now gives a 95% bootstrap interval for each
score, and a paired bootstrap for the difference between two models (fix
written with Claude Code, then reviewed and checked as described below):

```python
def scores(model, X, y, n_boot=N_BOOT, seed=config.RANDOM_STATE):
    # point value + 95% percentile interval over 2,000 draws of the rows
    # (keys macro_f1_low / macro_f1_high, balanced_accuracy_low / _high);
    # n_boot=0 on the training set, where an interval means nothing
    ...

def compare(model_a, X_a, model_b, X_b, y, n_boot=N_BOOT, seed=config.RANDOM_STATE):
    # same draws for both models -> interval of macro-F1(b) - macro-F1(a)
    # and share of draws where b does not beat a
    ...
```

Design choices we checked: the model is never refitted (the interval only
covers the evaluated rows; the training variability is the CV std); fixed
seed, so the intervals are reproducible; `labels=config.CLASSES` in the F1 so
a class absent from a draw counts as 0 instead of being dropped. Notebook 03
gets a new section 4b with the paired comparisons, and the texts with the
"0.02 threshold" were replaced.

**Verification:**

- Unit checks: a model compared with itself gives a difference of exactly 0;
  `n_boot=0` returns the same point values as before.
- Coverage by simulation: a classifier with a known macro-F1 (0.798 on a
  population of 200,000 rows), 200 independent validation sets of 1,435 rows:
  the 95% interval contains the true value 187 times out of 200 (93.5%,
  expected 95% +/- 1.5%).
- Notebooks 02 and 03 re-executed end to end without errors. All point scores
  are identical to the committed version (checked column by column on the 3
  metric CSV files); only the interval columns are new.
- Results on the validation set (2,000 paired draws, `results/metrics/03_paired_bootstrap.csv`):

| Comparison (B minus A) | Gap | 95% interval | B not better |
|---|---|---|---|
| gradient boosting - baseline | +0.094 | [0.068, 0.118] | 0.00% |
| random forest - baseline | +0.072 | [0.047, 0.096] | 0.00% |
| gradient boosting - random forest | +0.022 | [0.004, 0.039] | 0.65% |
| gradient boosting - SVM | +0.030 | [0.010, 0.051] | 0.15% |

What changed in our conclusions:

- The +0.05 goal is now supported, not only reached: even the lower bound of
  the gain (+0.068) is above it. Still to be confirmed on the test set.
- Gradient boosting vs random forest: the AI's rule said "noise", P-04 said
  "we do not say one is better yet". The paired test gives a positive gap,
  but it is at the limit after a Bonferroni correction for the 4 comparisons
  (0.0065 vs 0.025 / 4 = 0.006), and in CV the gap is only 0.007. We conclude
  that gradient boosting is not worse and probably slightly better, and we
  keep both models for week 3.

Remaining limit: the validation set has been used to compare several models,
so it is no longer a fully unbiased estimate; only the test set, used once
with the same intervals, will be.

---
