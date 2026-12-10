# Contributions – Module Ownership Matrix

Each student owns one module of the pipeline and must be able to explain every
function, hyperparameter and library call in it during the oral defense. The
reviewer reads the code of the module and can explain it too.

We are 3 students for 4 modules, so one student owns two modules.

| Module | Files | Owner | Reviewer |
|---|---|---|---|
| 1. Data loading & EDA | `src/data.py`, `notebooks/01_data_exploration.ipynb`, `data/DATA_DICTIONARY.md` | Nils Demougeot | Edgar Merceron |
| 2. Preprocessing, missing values & baselines | `src/config.py`, `src/preprocessing.py`, `notebooks/02_preprocessing_baseline.ipynb`, `notebooks/02b_missing_values.ipynb` | Edgar Merceron | Nils Demougeot |
| 3. Models & final choice | `src/models.py`, `notebooks/03_models_experiments.ipynb`, `05_tuned_models`, `08_ensemble`, `09_neural_network`, `10_final_choice` | Nils Demougeot | Edgar Merceron |
| 4. Evaluation, feature selection & report | `src/evaluation.py`, `notebooks/06_feature_selection.ipynb`, `07_binary_task`, `04_final_evaluation`, `report/` | Sacha Sommier | Nils Demougeot |

Most of the code and text of notebooks 04 to 10 and the first draft of the
report were produced with Claude Code, then read, checked and corrected by the
owner of each module. The prompts are in PROMPT_LOG.md and the flaws we caught
are in AI_AUDIT.md.

## Work done

| Student | Work | Governance entries |
|---|---|---|
| Edgar Merceron | Missing-value study (notebook 02b) and the 2 missing-value indicators in the shared pipeline; EDA moved to the training set only (as reviewer of module 1); tuned random forest v0.2 (notebook 05) and check of its train/CV gap (as reviewer of module 3) | P-05, A-03, A-04, A-06 |
| Nils Demougeot | EDA (notebook 01) and data dictionary; split, preprocessing pipeline and baselines (notebook 02); AutoML v0.1 and state of the art (notebook 03); tuned gradient boosting v0.2 (notebook 05); ensembles v0.3 (notebook 08); MLP v0.4 (notebook 09); choice of the final model and test plan (notebook 10) | P-02, P-03, P-04, A-01, A-02, A-08 |
| Sacha Sommier | Repository structure and environment; confidence intervals and paired bootstrap in the evaluation module; feature selection with and without flags (notebook 06); binary task (notebook 07); final evaluation on the test set (notebook 04); LaTeX report | P-01, P-06, A-05, A-07 |
