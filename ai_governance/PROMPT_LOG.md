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

**Prompts (original, in French):**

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
