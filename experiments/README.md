# Experiments: what the wrong choices would do

⚠️ **This code deliberately breaks the project's rules** (it bypasses `src/pyra/domain/feature_policy.py`) to *measure* what those rules protect against. It lives outside `src/` so that no production code (training, API) can import it. A test (`tests/test_final_evaluation.py`) checks this. Nothing here is saved as a model or served.

```bash
.venv/bin/python experiments/run_experiments.py    # ≈ 25 s → reports/experiments.md
```

| Experiment | Question | Result (validation 2021–2022) |
|---|---|---|
| **A. Leakage ladder** | What score would a careless pipeline report? | `r2_log` −0.01 (honest) → 0.09 (hindsight flag) → 0.48 (during-fire) → 0.78 (after-fire) → **0.99** (emissions) |
| **B. Random vs by-year split** | Does a random split flatter the model? | Random CV `r2_log` **+0.09**; the same model on later years **−0.18** |
| **C. Add-on features** | Do `region_id`, drought or weather help, if they were pre-ignition? | None significantly. Drought comes closest, and it mostly copies the hindsight flag |

All three train on 2001–2020 and score on 2021–2022. **The test years 2023–2026 are never used here**; only `python -m pyra.evaluation.final_evaluation` touches them.
