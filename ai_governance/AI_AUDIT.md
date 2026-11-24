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
