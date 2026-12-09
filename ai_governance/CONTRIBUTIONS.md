# Contributions – Module Ownership Matrix

Each student owns one module of the pipeline and must be able to explain every
function, hyperparameter and library call in it during the oral defense. The
reviewer reads the code of the module and can explain it too.

We are 3 students for 4 modules, so one student owns two modules.

| Module                                    | Files                                                                                                                              | Owner                          | Reviewer       |
| ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ | -------------- |
| Data loading & EDA                        | `src/data.py`, `notebooks/01_data_exploration.ipynb`, `data/DATA_DICTIONARY.md`                                              | Nils Demougeot                 | Edgar Merceron |
| Preprocessing, missing values & baselines | `src/config.py`, `src/preprocessing.py`, `notebooks/02_preprocessing_baseline.ipynb`, `notebooks/02b_missing_values.ipynb` | Edgar Merceron                 | Nils Demougeot |
| Models & experiments                      | `src/models.py`, `notebooks/03_models_experiments.ipynb`                                                                       | Nils Demougeot & Sacha Sommier | Sacha Sommier  |
| Evaluation & report                       | `src/evaluation.py`, `notebooks/04_final_evaluation.ipynb`, `report/`                                                        | Sacha Sommier                  | Edgar Merceron |

## Work done so far

| Student        | Work                                                                                                                                                              | Governance entries           |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| Edgar Merceron | Missing-value study (notebook 02b), 2 missing-value indicators in the shared pipeline, EDA moved to the training set only, final decisions in the data dictionary, tuned random forest v0.2 (notebook 05) | P-05, A-03, A-04, A-06 |
| Nils Demougeot | EDA (notebook 01), data dictionary, split and preprocessing pipeline, baselines (notebook 02), AutoML v0.1 and state of the art (notebook 03), tuned gradient boosting v0.2 (notebook 05), choice of the final model (notebook 10) | P-02, P-03, P-04, A-01, A-02, A-08 |
| Sacha Sommier  | Repository structure, environment, report skeleton, confidence intervals and paired bootstrap in the evaluation module, feature selection with and without flags (notebook 06) | P-01, P-06, A-05, A-07 |

## Weekly plan

| Week                           | Edgar Merceron                          | Nils Demougeot                               | Sacha Sommier                           |
| ------------------------------ | --------------------------------------- | -------------------------------------------- | --------------------------------------- |
| 1 – Definition & data         | Loads the data, column descriptions     | Background on KOI vetting, context section   | First EDA (class counts, distributions) |
| 2 – Preparation & baseline    | Missing-value study and handling        | Preprocessing pipeline, train/val/test split | Two baselines and first scores          |
| 3 – Models & experiments      | Random forest (training + tuning)       | Gradient boosting (training + tuning)        | Feature selection, with/without flags   |
| 4 – Evaluation & presentation | Final test evaluation, model comparison | Error analysis and limitations               | Report and slides                       |
