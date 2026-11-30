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
- **Related prompt:** P-02 (code produced in step 5, question raised by Nils in
  step 6), left open in P-03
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
