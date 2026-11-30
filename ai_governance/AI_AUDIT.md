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
