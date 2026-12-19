# How PYRA is tested, and how the model was chosen

Testing a machine-learning system has **five levels**. Each answers a different question, and passing one does not imply passing the others.

| Level | Question | How | Command |
|---|---|---|---|
| 1. Code | Does each function do what it says? | 110 automated tests (pytest) | `.venv/bin/python -m pytest -q` |
| 2. Model behaviour | Does the saved model act sensibly for *any* input? | behaviour tests | `pytest tests/test_model_behaviour.py -v` |
| 3. Model choice | Which model and settings, without over- or underfitting? | time-ordered CV, train vs validation error | `python -m pyra.evaluation.diagnostics` |
| 4. Final performance | How good is it on years nobody looked at? | one evaluation on 2023–2026 | `python -m pyra.evaluation.final_evaluation` |
| 5. Service | Does the API answer correctly, in Docker, on both architectures? | API tests + manual checks | `pytest tests/test_api.py`, `/docs`, `curl` |

Every run of levels 3 and 4 (and training, and the experiments) leaves a record in the **run log** `runs/`: see the end of this page.

---

## Level 1: Code (unit tests)

`tests/` holds 110 tests. Typical examples:
- the loader finds the CSV from any folder, and gives a clear error when it is missing;
- validation catches deliberately broken data (a missing column, a negative area, a wrong date…);
- `model_inputs()` **refuses** leaking columns;
- day 1 and day 365 give nearly identical sin/cos values;
- the split never mixes years, and the bootstrap gives an interval below 0 for a clearly better model;
- `src/` never imports `experiments/` (the rule-breaking demos).

## Level 2: Model behaviour (`tests/test_model_behaviour.py`)

Metrics say how good the model is *on average*. Behaviour tests check properties that must hold *for every input*:

| Test | Why it matters |
|---|---|
| finite, positive area for 42 regions × 5 dates | no crash, no negative hectares |
| deterministic | the same question always gets the same answer |
| 31 December ≈ 1 January | the cyclical date works |
| **leaking values passed by mistake are ignored or refused** | no leakage possible at prediction time |
| estimates stay within the sizes seen in training | no absurd extrapolation |
| the 80 % range contains the estimate | a coherent answer |
| mirrored latitude changes the answer | the hemisphere is used |

## Level 3: Choosing the model without over- or underfitting

### The procedure (step 5)

1. **Three candidates**, from simple to flexible: Ridge (linear), Random Forest, XGBoost.
2. **Each has a small grid of settings**, 22 configurations in total. The settings control complexity:
   - Ridge `alpha`: larger = simpler;
   - Random Forest `min_samples_leaf`: larger = simpler;
   - XGBoost `max_depth`: larger = more complex.
3. **Each configuration is scored with time-ordered cross-validation** inside 2001–2020: train on 2001–2015 and validate on 2016, then train on 2001–2016 and validate on 2017, and so on up to 2020 (5 folds). It is never scored on its training data, and never with a random split (experiment B shows that a random split inflates the score from −0.18 to +0.09).
4. **Within each model, the configuration with the lowest *CV* error is kept**, not the lowest training error.
5. **The three winners are compared on 2021–2022** (validation) against four baselines, with a bootstrap significance test.
6. **The selected model is retrained on 2001–2022 and evaluated once on 2023–2026.**

### How to spot overfitting and underfitting

| Training error | Validation error | Diagnosis |
|---|---|---|
| low | much higher | **overfitting**: memorises the training years |
| high | about the same, near the baseline | **underfitting / no signal** |
| lower | close, and below the baseline | **good fit** |

**A trap found here:** even the baseline, a single constant that *cannot* overfit, has a validation error 0.22 above its training error. The reason is that the 2019 and 2020 folds are exceptional fire years. So the overfitting test is the **excess gap** = the model's gap minus the baseline's gap.

### What the diagnostics show (`reports/model_diagnostics.md`)

| Setting | Training error | CV error | Excess gap | Verdict |
|---|---:|---:|---:|---|
| XGBoost, depth 6, learning rate 0.1 | 1.519 | 2.250 | **+0.51** | strong overfitting, rejected |
| XGBoost, depth 4, learning rate 0.1 | 1.731 | 2.201 | +0.25 | overfitting, rejected |
| Random Forest, leaf 10, 50 % of features | 1.727 | 2.176 | +0.23 | overfitting, rejected |
| **Ridge, alpha 10 (selected)** | 1.948 | 2.162 | **−0.01** | no overfitting |
| **Random Forest, leaf 50** | 1.931 | 2.159 | +0.005 | no overfitting |
| **XGBoost, depth 2, learning rate 0.03** | 1.933 | 2.154 | −0.002 | no overfitting |
| Baseline | 1.992 | 2.215 | 0 (reference) | |

- **Overfitting was avoided by construction.** Flexible settings fit the training years better (training error down to 1.52) but the new years worse (CV up to 2.25). Because the search is scored on CV error, it rejected them automatically.
- **The chosen models underfit, and that is not a choice: it is the data.** Their error is only about 0.05 below the baseline, and the **learning curves** flatten: more of the same data would not help. A more complex model would not help either; it would only overfit. The only remedy is more informative inputs.
- **Why Ridge, when XGBoost had a slightly lower CV error?** On 2021–2022, Ridge was best (2.038 vs 2.043). No difference between the three is significant, and Ridge is the simplest and the easiest to explain.

Figures:
- `reports/figures/diagnostics_validation_curves.png`: error vs setting, per model;
- `reports/figures/diagnostics_learning_curves.png`: error vs amount of data.

## Level 4: Final test (2023–2026, evaluated once)

| Metric | PYRA model | Baseline |
|---|---:|---:|
| `rmse_log` | 2.051 | 2.114 |
| `r2_log` | 0.047 | −0.013 |
| within ×2 | 27.6 % | 27.1 % |
| size class exact / within one class | 37.4 % / 83.4 % | 37.3 % / 77.3 % |

Difference −0.064, 95 % interval [−0.114, −0.021]: **small but significant**. Validation (2021–2022) showed no gain; the reason is in `reports/final_evaluation.md`.

### The "confusion matrix" of a regression model

A confusion matrix belongs to classification. To get the same view, fire sizes are grouped into 4 classes (the dataset's own thresholds: 1,000 / 10,000 / 50,000 ha), and the predicted class is compared with the real one:

| real ↓ / predicted → | Small | Medium | Large | Very large |
|---|---:|---:|---:|---:|
| **Small** (251) | 0 % | 86 % | 14 % | 0 % |
| **Medium** (687) | 0 % | 82 % | 18 % | 0 % |
| **Large** (484) | 0 % | 74 % | 26 % | 0 % |
| **Very large** (418) | 0 % | 65 % | 35 % | 0 % |

How to read it:
- **The model never predicts "Small" or "Very large".** It gives typical sizes of a place and season, not the fate of one fire.
- **There is a slight gradient.** The larger the real fire, the more often it was predicted "Large" (14 % → 35 %). That is the small signal (4.7 %) the model found.
- **A useful model would put most counts on the diagonal.** Only better inputs could achieve that.

Figure: `reports/figures/test_confusion_matrix.png` (and `diagnostics_confusion_validation.png` for 2021–2022).

## Level 5: The service

```bash
.venv/bin/python -m pytest tests/test_api.py -v          # 14 endpoint tests, no server needed
.venv/bin/uvicorn pyra.api.main:app --reload             # then open http://127.0.0.1:8000/docs
docker compose up -d && curl -s localhost:8000/health    # the real container
```

In `/docs` each endpoint has a **Try it out** button. Good things to try:
- the example request;
- a region outside its fire season (you get a warning);
- `"continent": "Mars"` (422, with the list of allowed values).

## The run log (`runs/`)

Every run of training, diagnostics, the final evaluation and the experiments writes:

```
runs/
  runs.jsonl                               one line per run: id, kind, time, git commit, key metrics
  20261219-185927_diagnostics/
    run.json                               params, metrics, git commit, data SHA-256, library versions
    all_settings.csv                       the 22 configurations: training vs CV error, gap
    fit_diagnosis.csv, confusion_validation.csv, baseline_folds.csv
  20261219-185917_final_evaluation/
    run.json, metrics_by_group.csv, confusion_test.csv
  20261219-190011_experiments/
    run.json, leakage_ladder.csv, split_comparison.csv, add_on_features.csv
```

To list all runs:

```bash
.venv/bin/python -c "from pyra.tracking.run_log import read_runs; print(read_runs()[['run_id','kind','git_commit']])"
```

The git commit and the data fingerprint in each record mean any result can be traced to the exact code and data that produced it. This is the role MLflow would play in a larger project.
