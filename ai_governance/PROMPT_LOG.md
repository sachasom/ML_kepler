# Prompt Log

4–6 high-stakes interactions (at least 1 per student), showing how the LLM was
constrained with data schema, leakage boundaries, statistical assumptions and
fallback tests. Show the iteration from a bare prompt to a constrained one.

Topics to cover: feature engineering & leakage prevention; statistical test
selection and assumption checking (normality, collinearity, class imbalance);
model selection, hyperparameter tuning and metric choice.

---

## Entry template

### P-XX –

- **Author:** <student></student>
- **Date:** YYYY-MM-DD
- **Tool / model:** <e.g. Claude, ChatGPT>
- **Module / decision at stake:** <...>

**Bare prompt (v1):**

```
...
```

**Problem with the answer:** <...>

**Constrained prompt (v2):**

```
Data schema: ...
Leakage boundaries: ...
Assumptions to verify: ...
Fallback if violated: ...
```

**Outcome / what we kept and why:** <...>

---

## Logged interactions

### P-01 – Repository scaffolding and environment setup

- **Author:** Sacha Sommier
- **Date:** 2026-11-24
- **Tool / model:** Claude Code (Claude Opus 5.5)
- **Module / decision at stake:** project structure, reproducibility, leakage
  boundaries encoded in `src/config.py`

**Prompts:**

```
Read the files in instructions/ (course guidelines, governance brief, our project
specification) and data/cumulative.csv. Then check the repository skeleton against them:
- the structure must match the mandatory Moodle .zip (requirements.txt, notebooks/,
  src/, report/, ai_governance/ with CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md);
- paths relative to the repo root, a single fixed random seed, pinned dependencies;
- raw data in data/raw/ is never modified;
- identifiers, koi_pdisposition and koi_score are excluded from the features, and the
  koi_fpflag_* columns are listed separately;
- module files contain docstrings only: we write the ML code ourselves.
Fix anything that does not comply and list the assumptions we must verify.
```

**Context given to the AI:** the three files in `instructions/` (course
guidelines, governance brief with the mandatory `.zip` structure, our project
specification) and `data/cumulative.csv`.

**What the AI generated:**

- folder tree (`data/raw`, `data/processed`, `notebooks/`, `src/`, `models/`,
  `results/`, `report/`, `ai_governance/`) and moved `cumulative.csv` to
  `data/raw/`;
- `README.md`, `.gitignore`, `requirements.txt` (pinned versions);
- `src/config.py`: relative paths, `RANDOM_STATE = 42`, split sizes,
  target name, `EXCLUDED_COLUMNS` and `FP_FLAGS`;
- empty module stubs (`src/data.py`, `preprocessing.py`, `models.py`,
  `evaluation.py`) and 4 notebook skeletons;
- templates for `CONTRIBUTIONS.md`, `PROMPT_LOG.md`, `AI_AUDIT.md`;
- LaTeX skeleton `report/main.tex` following the course report template;
- the `.venv` virtual environment.

**Human review / what we kept and why:**

- Kept the leakage-related exclusions in `config.py` (`koi_pdisposition`,
  `koi_score`, identifiers) because they match the decisions already made in
  our specification, not because the AI proposed them.
- Module stubs were deliberately left empty: each owner writes and defends
  their own module.
- The AI-proposed dependency pins were not trusted as-is: they were checked by
  actually installing them in a fresh venv (see `requirements.txt`).
- **Still to verify by the team:** the exact list of excluded columns
  (complete after EDA) and the module ownership split (4 modules for 3
  students).

---

### P-02 - Exploratory data analysis, step by step

- **Author:** Nils Demougeot
- **Date:** 2026-11-30
- **Tool / model:** Claude Code (Claude Opus 5.5)
- **Module / decision at stake:** EDA (`notebooks/01_data_exploration.ipynb`):
  which columns become features, leakage checks, missing values, outliers

The EDA was not asked in one prompt. We split it into small steps and checked
each answer before going to the next one (prompts translated from French).

**Step 1 - plan**

```
Read the week 2 instructions in instructions/ and list what we have to deliver.
I want to learn, not just copy: tell me which parts I should do myself first and
where the AI can help.
```

**Step 2 - load and inspect (done by hand, AI only answered my questions)**

```
How do I start notebook 01? Is the dataset already loaded?
How do I get the % of missing values per column, sorted?
```

The AI pointed out a mistake in my own plot: I plotted proportions (0 to 1) with
an axis labelled "%".

**Step 3 - data dictionary**

```
Here is the NASA page "Data columns in Kepler Objects of Interest Table".
Make a table of the 50 columns of our CSV only: meaning, unit, role, and a
"Keep?" column left as "?" until the EDA is done. Simple English, no AI phrasing.
```

**Step 4 - check my own findings**

```
Here are my remarks on the missing values (koi_teq_err1/2 empty, kepler_name
mostly empty, koi_time0bk_err2 an outlier?). Is this useful? What did I miss
before the correlations?
```

The AI corrected my outlier guess (errors in days, err2 = -err1) and listed what
was missing: class counts, rows missing together, missingness by class,
duplicates, KOIs sharing a star.

**Step 5 - full EDA with evidence**

```
Implement the EDA in notebook 01, in separate sections. Every claim must come
with numbers or a plot. For each section: findings, then a decision for the
model inputs. Keep the dictionary with "?" at the top and add a simpler
decision table at the end.
```

Constraints we gave or checked in this step:

- Leakage boundaries: identifiers, `kepler_name`, `koi_pdisposition` and
  `koi_score` never used as inputs; the leakage is shown with numbers, not only
  taken from the documentation. Any new feature must not use the labels of
  other rows (`n_koi_on_star` only counts KOIs per star).
- Assumptions checked: skewness (log scale), Spearman instead of Pearson
  because the columns are far from normal, whether values are missing at random
  (they are not: confirmed planets almost never have gaps), class imbalance
  (macro-F1 instead of accuracy).
- No value computed in the EDA (medians, scaling) is reused by the models: all
  transforms are fitted later inside the Pipeline.

**What we kept and why:**

- Decisions we own and can defend: keep the outliers (95 to 99% of the extreme
  values are false positives), drop `koi_insol` (same information as
  `koi_teq`), `koi_time0bk` (observation date) and `koi_tce_delivname`
  (catalogue history), add `n_koi_on_star`.
- Reviewing the step 5 result exposed a real flaw: the analyses that look at
  the target were run on the whole dataset, test rows included. It was first
  kept as an open point, then fixed by running the EDA on the training set only (A-04).
- Errors caught during this work: A-02 (AI_AUDIT.md), plus a wrong sentence
  about the overlap of missing rows, found during the review in P-03.

---

### P-03 - Preprocessing, split and baselines

- **Author:** Nils Demougeot
- **Date:** 2026-11-30
- **Tool / model:** Claude Code (Claude Opus 5.5)
- **Module / decision at stake:** `src/preprocessing.py` (split and pipeline),
  `notebooks/02_preprocessing_baseline.ipynb`, metric and hyperparameter choice

**How we used the AI.** The AI helped us on this step: it wrote the code of
the split, the pipeline and the baselines from our instructions. We set the
rules it had to follow, checked the results, asked for corrections where
something was wrong, and took the decisions listed below.

**Step 1 - the request and the rules we set**

```
Implement the preprocessing we decided in the EDA, then the stratified split,
the pipeline and the two baselines. Reusable code in src/, the steps and
explanations in notebook 02. Keep the code simple.
```

Rules (from the course and from our EDA):

- 70/15/15 split, stratified on the target, fixed seed. The test set is created
  but not used before the final evaluation.
- Imputation, log transform and scaling only inside a scikit-learn `Pipeline`,
  so they are fitted on the training data (and again on each training fold
  during CV).
- Macro-F1, balanced accuracy and confusion matrix. No accuracy alone: 52.5% of
  the rows are false positives.
- `C` and `class_weight` of the logistic regression chosen by 5-fold CV on the
  training set, not on the validation set.

**Step 2 - the review we asked for**

```
Re-read notebooks 01 and 02 objectively: does it answer the question, did we
miss anything, is anything wrong? Check that they run without Python errors.
```

**What came out of it and what we decided:**

- The review found three problems: a false sentence in the EDA about which rows
  are missing together, the lost data dictionary (A-02), and a check announced
  in the EDA but never done (folds grouped by star). The check was added: 0.649
  with folds grouped by star against 0.647 with normal folds, so we kept the
  plain stratified split.
- The missing-value indicator crashed silently during CV (A-01).
- We chose to leave the "EDA on the whole dataset" issue open for now (see
  P-02). It was fixed afterwards (A-04).
- Results: logistic regression 0.627 macro-F1 on validation (0.833 with the
  flags), majority class 0.230.

---

### P-04 - AutoML v0.1, risks and state of the art

- **Author:** Nils Demougeot
- **Date:** 2026-11-30
- **Tool / model:** Claude Code (Claude Opus 5.5)
- **Module / decision at stake:** `src/models.py`, `notebooks/03_models_experiments.ipynb`,
  model selection, hyperparameter search, choice of reference papers

**How we used the AI.** The AI helped us write the AutoML code and the risks
section, and helped us summarize the papers of the state of the art. We chose
what the AutoML search had to cover, required that every number of the state of
the art come from the paper itself, and decided how to read the results.

**Step 1 - AutoML**

```
Implement AutoML v0.1: several standard models tested automatically with a
hyperparameter search (RandomizedSearchCV, 5-fold CV), same split and pipeline
as notebook 02. Keep it simple.
```

Rules for this step:

- Same metric as the baselines (macro-F1).
- The preprocessing choices (missing-value indicators, number of features kept)
  are part of the searched pipeline, so they are refitted inside each fold.
- Settings chosen on the training folds only; validation only to check them;
  test set not used.
- Show the train/CV gap of each model to spot overfitting.

**Step 2 - risks**

```
Add a short section on risks, failure modes and the plan for the next weeks,
based on what we actually observed.
```

**What we checked / kept:**

- CV and validation give the same ranking: gradient boosting (CV 0.730,
  validation 0.720), then random forest, SVM, tree, KNN, logistic regression.
  That is +0.09 of macro-F1 over the baseline on validation, still to confirm
  on the test set.
- KNN scores 1.0 on its training set only because of `weights="distance"`
  (each point is its own neighbour), so this number says nothing.
- Gradient boosting and random forest are closer than the variation between
  folds: we do not say one is better yet.
- No model removed any feature: the filter selection does not help.
- Papers: we only kept numbers read in the papers themselves. Kept: Marín Díaz
  (2025), same 3 classes, macro-F1 0.69 (CANDIDATE F1 0.51); Kopparapu et al.
  (2026), binary task without candidates, F1 0.90; Sturrock et al. (2019), binary
  task with the flags, F1 0.984 on training metrics.

---

### P-05 - Missing values: imputation strategy and indicators

- **Author:** Edgar Merceron
- **Date:** 2026-11-30
- **Tool / model:** Claude Code (Claude Opus 5.5)
- **Module / decision at stake:** missing values
  (`notebooks/02b_missing_values.ipynb`): how to impute, and which
  missing-value indicators to keep

**Step 1 - bare prompt (v1)**

```
Propose a simple way to handle the missing values in our dataset, and explain
each step.
```

**Problem with the answer:** the prompt set no rules, so the AI chose the
strategies, the models and the protocol by itself. The result was usable, but
the choices were not ours, and one number in the text was wrong (85.5% of false
positives among the KOIs without a fit was first written as 79%).

**Step 2 - question on the result**

```
Why does the "with indicators" option of notebook 02 add 10 columns?
```

Answer: one 0/1 column per feature that has missing values, but 8 of these
features are always missing together, so 8 of the 10 columns are identical.

**Step 3 - constrained prompt (v2)**

```
Propose a simpler version of the missing-value handling for our 13 baseline
features, in order to keep only the information that really helps the model.
Data schema: the 13 numeric columns of config.BASE_FEATURES, target
  koi_disposition (3 classes), training set only (6,694 rows).
Leakage boundaries: imputer and indicators inside the Pipeline, fitted on the
  training folds only; an indicator may only use the missingness of its own
  row, never the labels; validation and test sets not used.
Assumptions to verify: are the columns missing one by one or together in
  blocks? Does missingness depend on the class (not missing at random)?
Protocol: macro-F1, the same 5 stratified folds for every strategy, fixed model
  settings, strategies compared fold by fold.
Fallback if violated: if the indicators do not beat plain median imputation on
  most folds, keep the median alone.
```

**Outcome / what we kept and why:**

- The 8 columns of the transit fit are always missing together (269 training
  rows), and `koi_tce_plnt_num` forms a second block (251 rows). Missingness
  depends on the class: no confirmed planet among the KOIs without a fit.
- Kept: median imputation + 2 indicators (`no_fit`, `no_tce`). Same CV
  macro-F1 as the 10 indicators (0.656), better than the median alone on 5/5
  folds for the logistic regression.
- Dropped: KNN imputation (0.647, no gain, harder to explain).

---

### P-06 - LaTeX report written with AI assistance

- **Author:** Sacha Sommier
- **Date:** 2026-12-09
- **Tool / model:** Claude Code (Claude Opus 5.5)
- **Module / decision at stake:** `report/main.tex`, `report/references.bib`,
  final report `Report_Group_XX.pdf`

**How we used the AI.** None of us knew LaTeX. We used the AI to turn our
notebook results and notes into a LaTeX report: the document structure, the
tables, the figures, the BibTeX citations and the compilation. The analysis,
the numbers and the conclusions come from our notebooks. The prompt was
written so that the AI could not add any of its own.

**Prompt**

```
Write our report in LaTeX (English) in report/main.tex, following the course
template: business scope, problem formalisation and methods, methodology
(data, missing values, imbalance, outliers, split, hyperparameters), results
(metrics, overfitting, comparison with the baseline), discussion and
conclusion. Use only what is in our notebooks and in results/metrics/*.csv:
every number must come from these files, with its 95% bootstrap interval,
and if a number is missing write \todo{} instead of a value. Cite only keys
that already exist in report/references.bib and never add a reference.
Do not say a model is better than another when the paired bootstrap
interval contains 0. Keep the results with the flags and the binary task in
separate subsections. Use booktabs tables and the figures of
results/figures/, and make sure it compiles with pdflatex and bibtex.
```

**Rules behind this prompt:**

- The AI only handles the LaTeX form. It must not create content: no new
  numbers, no new references, no conclusion that is not in the notebooks.
- References are restricted to `references.bib`, because an AI can invent
  articles that look real.
- Every claim of the form "model A is better than model B" must be backed by
  the paired bootstrap of `compare()`.

**What we checked / kept:**

- Every number of the PDF compared with the CSV files
- Every `\cite{}` checked in `references.bib`, and every reference checked on
  Google Scholar or by its DOI.
- `\todo{}` left by the AI and how we filled them
- Paragraphs rewritten by us
- Compilation with pdflatex and bibtex without errors.

---
