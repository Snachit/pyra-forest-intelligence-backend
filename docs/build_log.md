# PYRA: Build Log (what was built, why, and how it connects)

One entry per step, added when the step is finished. Each entry answers the project's five questions: **what** it does, **why** we need it, **how** it works, **which module** is responsible, and **how it connects** to the rest. Each entry ends with a short line you can use at the defence.

| Step | Date | Commit | Summary |
|---|---|---|---|
| 0 | 17 Dec | (reports) | Dataset audit and provenance investigation |
| 1 | 19 Dec | `00193a3` | Repository setup |
| 2 | 19 Dec | `c6a183e` | Config, feature policy, loader, validation |
| 2b | 19 Dec | `72a669a` | Docker (multi-architecture) + Compose, API skeleton, this log |
| 3 | 19 Dec | `72bcc3d` | Feature engineering and preprocessing pipelines |
| R | 19 Dec | (review) | Review of the R EDA: what it covers, what the audits added |
| 4 | 19 Dec | `fd58ace` | Chronological split, metrics, baselines |
| 5 | 19 Dec | `0096c2d` | Model tuning, selection with significance test, model card |
| EDA | 19 Dec | `f0413e5` | Explained EDA folder (`eda/`), 9 figures, rebuilt R script |
| 6 | 19 Dec | `a963c09` | Final test evaluation, leakage ladder, split demo, add-on tests |
| 7 | 19 Dec | `9442374` | Prediction API: /model/info, /regions, /predict, /predict/region |
| 6b | 19 Dec | see git log | Run log, over/underfit diagnostics, size-class confusion matrices, testing guide |

---

## Step 0: Dataset audit and provenance (before any code)

**What.** Two reports: `reports/dataset_audit.md` (columns, quality, target, leakage, split strategy) and `reports/dataset_provenance.md` (origin, authenticity, measurement timing), plus the read-only script `investigations/provenance_checks.py`.

**Why.** A model is only as honest as its inputs. The audit found that the most predictive columns are **derived from the target**: `severity` is an exact threshold rule on burned area and fire radiative power, emissions are burned area times a factor, and evacuations follow from severity. The provenance investigation found strong evidence that the dataset is **synthetic**: events dated after the file was written, an `enso_phase` that is a sine wave of the year, satellites used before launch, and a fire larger than the state it burned in.

**How.** Descriptive statistics, Spearman correlations, η² (share of variance explained by a grouping), exact-rule search, file metadata, and a comparison with NOAA's official ENSO index. No model was trained.

**Connects to.** Every later step: the feature policy (step 2) encodes the audit's decisions, and the README and API state the dataset's limits.

> **Defence line:** "Before training anything I audited every column. Six groups of columns leak the answer, and the data is very likely synthetic, so I designed the pipeline around that."

---

## Step 1: Repository setup

**What.** A git repository with `.gitignore`, `README.md`, `Data/README.md`, and requirements split into three files.

**Why.**
- **Version control** is the base of reproducibility: every result can be traced to an exact version of the code.
- **The CSV is not committed.** Its provenance and licence are unknown, so publishing it would be risky. Instead, its **SHA-256 fingerprint** is recorded, so anyone can check they have the identical file.
- **Requirements, split by purpose:**

| File | Content | Used for |
|---|---|---|
| `requirements.txt` | 9 direct runtime dependencies, pinned | running the pipeline and API |
| `requirements-dev.txt` | Jupyter, plotting, pytest | development only |
| `requirements-lock.txt` | the original full `pip freeze` (128 packages) | rebuilding the exact environment |

**How.** `git init -b main`; ignore rules for `.venv/`, caches, `.DS_Store`, `Data/*.csv`, `models/*.joblib`.

> **Defence line:** "The repository records the exact data fingerprint and the exact dependency versions, so anyone can reproduce my results."

---

## Step 2: Config, feature policy, loader, validation

**What and where.**

| Module | Layer | Responsibility |
|---|---|---|
| `src/pyra/config.py` | Configuration | Paths and experiment settings, in one place |
| `src/pyra/domain/feature_policy.py` | **Domain** | The role of each of the 39 columns, with a reason |
| `src/pyra/data/loader.py` | Infrastructure | Read the CSV. Nothing else. |
| `src/pyra/data/validation.py` | Infrastructure | Check the data matches the pipeline's assumptions |
| `pyproject.toml` | Packaging | Makes `pyra` importable from anywhere |
| `tests/` | Quality | 23 tests proving the safeguards work |

**Why and how, module by module.**

- **`config.py`:** *Paths are anchored on the code file, not on the terminal's folder.* `Path(__file__).resolve().parents[2]` always points to the backend root, wherever you start Python from (terminal, notebook, API server, tests, Docker). The environment variable `PYRA_DATA_PATH`, set in the shell or a git-ignored `.env`, can point to another copy of the data. Experiment settings (cut-off date, split years, random seed) also live here, so every experiment can state exactly which settings it used.
- **`feature_policy.py`:** *Which columns may be used before ignition is a business rule, so it lives in the domain layer.* Each column has exactly one role:
  - **target**: the value to predict;
  - **core input**: used by the main model;
  - **ablation input**: tested only in labelled side experiments;
  - **split**: used to split or filter, never as input;
  - **excluded**: never used, with the reason.

  If a column is given two roles by mistake, the module refuses to load.
- **`loader.py`:** *One way to read the data, shared by everything.* It parses dates strictly, so a malformed date raises an error instead of becoming a silent `NaT`. It computes the file's SHA-256. If the file is missing, the error shows the full resolved path and how to fix it.
- **`validation.py`:** *A model trained on silently broken data gives silently wrong answers.* Eight checks: expected columns, types, missing values, physical ranges (latitude, longitude, month, day of year, target > 0), unique IDs, `date` agreeing with `year`/`month`/`day_of_year`, **columns without a role in the feature policy**, and the checksum. Problems are reported at two levels:
  - **error**: an assumption is broken, and training must stop;
  - **warning**: a known, documented issue handled later (e.g. the 8 future-dated events).
- **Tests:** each check is proven by feeding it a deliberately broken copy of the data (a dropped column, latitude = 123, a duplicated ID, …).

**How it connects.**

```
config ──► loader.load_raw_dataset() ──► validation.validate_dataset() ──► features (step 3) ──► training
                                                  ▲ uses
                                    feature_policy (domain)
```

Dependencies point **inward**: infrastructure (`data/`) uses the domain (`feature_policy`), never the other way round. That is the core rule of clean architecture.

**Check it yourself.**

```bash
.venv/bin/python -m pyra.data.loader   # works from any folder
.venv/bin/python -m pytest -q
```

> **Defence line:** "Before any model sees the data, it passes a validation step. Every column has an explicit role with a reason, and a column without a role stops the pipeline. Leakage can't creep in by accident."

---

## Step 2b: Docker (multi-architecture), Compose, API skeleton

**What.**

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage image for the backend |
| `compose.yaml` | Runs the API with the dataset and models mounted; also defines the multi-architecture build |
| `.dockerignore` | Keeps `.venv`, `.git`, data, reports and tests out of the image |
| `src/pyra/api/main.py` | Minimal FastAPI app (`GET /`, `GET /health`), so the container can be tested. `/predict` comes in step 7. |

**Why.**
- **Docker** packages the code, the exact Python version and every library into one image. "It works on my machine" becomes "it works on any machine".
- **Multi-architecture** means one image name containing two builds: `linux/amd64` (Intel/AMD servers, most clouds, most classmates' PCs) and `linux/arm64` (Apple Silicon Macs, AWS Graviton). Docker automatically pulls the right one.
- **Compose** describes how to run the container (ports, volumes, environment) in a file instead of a long command. The dashboard will be added to it as a second service later.

**How the Dockerfile works.**
1. **Stage 1, `builder`:** creates a virtual environment and installs `requirements.txt`. The requirements are copied *before* the code, so Docker reuses this slow layer until dependencies change.
2. **Stage 2, `runtime`:** a fresh slim Python image that receives only the finished environment and `src/`. Compilers, pip caches and build files are left behind, so the image is smaller and safer.
3. **Security and correctness details:**
   - runs as a **non-root user** (`pyra`, uid 10001);
   - the dataset is mounted **read-only** (`./Data:/app/Data:ro`), so the container physically cannot modify it (verified: `touch` fails);
   - a **HEALTHCHECK** calls `/health` every 30 s;
   - `PYTHONPATH=/app/src` keeps the same folder layout as on your Mac, so `config.BACKEND_ROOT` resolves to `/app` with no code change.
4. **Smaller image:** on Linux, `xgboost` pulls in about 200 MB of NVIDIA GPU libraries that PYRA never uses. The container installs the official CPU-only build `xgboost-cpu` (same version, same `import xgboost`). This took the image from 1.35 GB to 808 MB on disk, about 172 MB to download per architecture.
5. **Not in the image:** the dataset (unknown licence) and trained models (they change without rebuilding). Both are mounted at run time.

**How multi-architecture works.** The `x-bake` block in `compose.yaml` lists both platforms. `docker buildx bake` reads it and builds both; Docker Compose ignores `x-` fields, so `docker compose up` stays fast and builds only for your own CPU. The `amd64` build is emulated on an Apple Silicon Mac. It took about 1 minute.

**Verified.**

```
docker buildx bake --load
pyra-backend:0.1.0
├─ linux/amd64   → python reports x86_64, xgboost 3.4.1 ok
└─ linux/arm64   → python reports aarch64, xgboost 3.4.1 ok
curl localhost:8000/health → {"status":"ok"}
docker compose run --rm api python -m pyra.data.loader → Validation PASSED, checksum expected
```

**Commands.**

```bash
docker compose up --build -d          # start the API → http://localhost:8000/docs
docker compose run --rm api python -m pyra.data.loader
docker compose down                   # stop
docker buildx bake --load             # build amd64 + arm64
```

> **Defence line:** "The backend ships as one multi-architecture image that runs identically on Intel and ARM machines, as a non-root user, with the dataset mounted read-only."

---

## Step 3: Feature engineering and preprocessing

**What and where.**

| Module | Layer | Responsibility |
|---|---|---|
| `src/pyra/domain/feature_policy.py` → `model_inputs()` | Domain | The **only** way to choose model inputs; refuses leaking columns |
| `src/pyra/features/engineering.py` | Features | Drop future-dated rows (D6); day of year → sin/cos; hemisphere flag |
| `src/pyra/features/preprocessing.py` | Features | sklearn pipeline: engineer → scale / one-hot, in a "linear" or "tree" variant |
| `tests/test_features.py` | Quality | 21 new tests (44 in total) |

**Why and how.**

- **`model_inputs()`: a lock on the inputs.** It returns the 6 core columns. It also accepts the ablation columns (`drought_index`, weather, `region_id`) when explicitly asked. Any other column (`severity`, emissions, the target, `year`, …) raises `FeaturePolicyViolation` with the reason. Leakage now needs deliberate effort, not just a typo.

- **Future-dated events (D6).** `exclude_future_events()` returns a *new* table without the 8 events dated after 18 Dec 2026. The CSV and the loaded table are never modified.

- **Cyclical day of year.** As a plain number, day 365 (31 Dec) looks 364 units away from day 1 (1 Jan), but they are one day apart. Placing each day on a circle fixes this:

  `doy_sin = sin(2π · day / 365)`, `doy_cos = cos(2π · day / 365)`

  Two values are needed: sin alone gives the same value for two different days (e.g. spring and autumn). Tests prove that 31 Dec → 1 Jan is the same distance as 1 Jan → 2 Jan, and that opposite seasons are at the maximum distance.

- **Hemisphere flag.** `is_southern_hemisphere = 1 if latitude < 0`. The same date means opposite seasons in Australia and in Canada; this lets models learn that interaction.

- **Preprocessing pipeline.** Two stages inside one sklearn `Pipeline`:

  ```
  raw 6 columns ─► engineer (doy_sin, doy_cos, is_southern_hemisphere) ─► encode ─► model (step 5)
  ```

  | | "linear" variant | "tree" variant |
  |---|---|---|
  | Numbers (lat, lon, sin, cos) | standardised (mean 0, sd 1) so coefficients are comparable | unchanged: trees only compare values within one feature |
  | Categories (continent, climate, vegetation) | one-hot, **first category dropped** (dummy-variable trap) | full one-hot |
  | Output | 56 features | 59 features |

**Three design choices that matter at the defence.**

1. **Fitted on the training years only.** The scaler's means and the list of known categories are learned from 2001–2020 and reused unchanged on later years and API requests. A test proves the latitude mean equals the *training* mean, not the mean of all data.
2. **Feature engineering lives inside the pipeline.** The API will send *raw* inputs (a date, a location, a vegetation type), and the saved pipeline does the rest with exactly the training code. Training and serving cannot drift apart. A test proves the fitted pipeline gives identical output after being saved and reloaded.
3. **Unknown categories don't crash.** A vegetation type never seen in training becomes all zeros instead of an error. The API will also validate categories before they reach the model.

**Finding: your R `alias()` result, confirmed in Python.** Even after dropping one category per column, the linear design matrix has **57 columns (with intercept) but rank 42**, so 15 exact linear dependencies remain. The reason: continent, climate zone and vegetation type are nested (a vegetation type belongs to at most 3 regions and 2 continents), so together they describe only **37 distinct landscape groups**.
- *Tree models:* no problem.
- *Linear Regression:* predictions are still well defined, but **individual coefficients are not unique**, so they cannot be interpreted one by one.
- *Decision for step 5:* use `Ridge` (linear regression with a small penalty, which makes the solution unique), or keep plain `LinearRegression` and only interpret predictions.

**Check it yourself.**

```bash
.venv/bin/python -m pyra.features.preprocessing   # shows the features each variant produces
.venv/bin/python -m pytest -q                     # 44 passed
```

> **Defence line:** "Time is encoded on a circle so December and January are neighbours. All preprocessing is fitted on the training years only and saved inside the model pipeline, so the API applies exactly the training transformations, and a leaking column cannot even be requested."

---

## Review: is the R EDA enough?

**Short answer.** Yes as a foundation, and **no further R work is needed before the defence**. Three things the ML step needed were missing; the Python audits (step 0) added them. Present them together: *R EDA → audit → pipeline*.

**What your R work covers well.**

| Analysis | Where | Verdict |
|---|---|---|
| Univariate: statistics, distributions, missing-value strategy, IQR outliers, `log1p` vs deletion (and why), Q-Q plots, 68-95-99.7 rule, bar/pie charts, events per year | `EDA/univariate analysis/` (5 scripts + FR report) | Thorough and well justified |
| Bivariate: Spearman matrix, weather vs burned area, burned area by season / region / vegetation / severity, categorical cross-tables | `EDA/Bivariate analysis/` (script + EN/FR reports) | Good; two readings need correcting (below) |
| Multivariate: Spearman on 10 numeric predictors, VIF with `car::vif`, `alias()` to find exact dependencies, corrected model | `EDA/Multivariate analysis/` | Correct method; **no saved script** |

**What was missing, and where it is now covered.**

1. **Leakage / availability.** The R analysis treated variables by their statistics. It never asked *"is this known before the fire?"* Your own Spearman table already shows the warning sign: CO₂ vs burned area = **0.984**, which is too perfect for a real predictor. → `reports/dataset_audit.md` §5: `severity` is an exact rule on area + FRP, emissions are area times a factor, and evacuations follow from severity.
2. **Data integrity.** No check of whether values are *plausible*. → `reports/dataset_provenance.md`: `season` mislabelled (1,775 events), 8 future dates, satellites before launch, a fire 212 % of Washington State, `enso_phase` a sine wave.
3. **A conditional (truly multivariate) finding.** Correlations look at pairs. The key structure only appears when conditioning: **drought is associated with burned area only through anomaly years** (Spearman 0.006 outside them). And in step 4: **regional differences do not carry over to later years** (below).

**Two bivariate readings to correct in your slides.**
- *Burned area by severity:* not a finding. Severity is *computed from* burned area, so the plot shows the definition, not a relationship.
- *Burned area by season:* the season labels are wrong for 1,775 Southern-Hemisphere events. Use month or day of year with the hemisphere instead.

**Your multivariate predictor list** included `enso_phase`, `climate_anomaly_year`, `human_caused` and `season`. All four are now excluded, with reasons. That is not a mistake in the EDA: EDA explores everything, and the feature policy decides afterwards.

**One action before the defence (10 min):** copy the multivariate code from `EDA/Multivariate analysis/.Rhistory` into `03_multivariate_analysis.R`. The history contains repeated runs, so keep one clean copy of each block.

> **Defence line:** "The R EDA described the data; the audit asked whether each variable is available before a fire and whether it is plausible. The two together decided the feature set."

---

## Step 4: Chronological split, metrics, baselines

**What and where.**

| Module | Layer | Responsibility |
|---|---|---|
| `src/pyra/training/dataset.py` | Application | `load_modelling_dataset()`: load → validate (stop on error) → drop future-dated events. The **single starting point** for every use case. |
| `src/pyra/training/split.py` | Application | `chronological_split()` (train / validation / test by year) and `expanding_window_folds()` (time-ordered CV for tuning) |
| `src/pyra/evaluation/metrics.py` | Evaluation | All PYRA metrics in one function |
| `src/pyra/evaluation/report.py` | Evaluation | Markdown table helper (no extra dependency) |
| `src/pyra/training/baselines.py` | Application | Global and per-region baselines (sklearn estimators) |
| `src/pyra/training/run_baselines.py` | Application | The step-4 use case; writes `reports/split_and_baselines.md` |
| `tests/test_split_metrics_baselines.py` | Quality | 17 new tests (61 in total) |

**The split (decision D8).**

| Set | Years | Events | Anomaly share | Used for |
|---|---|---:|---:|---|
| Train | 2001–2020 | 6,476 | 8.1 % | fitting models |
| Validation | 2021–2022 | 953 | 16.7 % | choosing between models |
| Test | 2023–2026 | 1,840 | 25.5 % | **once**, for the final report |

- The test set has 1,840 events, not 1,848: the 8 future-dated events are all in 2026.
- **Safeguards:** overlapping year ranges are refused, and so is any row that would fall in no set (nothing silently dropped).
- **Tuning without touching validation or test:** 5 expanding-window folds inside 2001–2020 (train 2001–2015 → validate 2016, …, train 2001–2019 → validate 2020). They return index pairs that plug directly into sklearn's `GridSearchCV(cv=...)`.

**Why time order matters.** PYRA must estimate future seasons from past ones, so evaluation must do the same. A random split would put fires from the same region and year on both sides, and the score would be inflated.

**Metrics (decision D10).** All take hectares and compute logs internally.

| Metric | Meaning | Role |
|---|---|---|
| `rmse_log`, `mae_log`, `r2_log` | errors on the log scale = **relative** errors (0.69 = a factor of 2) | primary, used to choose models |
| `within_factor_2`, `within_factor_10` | share of predictions between ½ and 2× (or ⅒ and 10×) the truth | **easy to explain** to the jury |
| `median_ae_ha`, `mae_ha`, `rmse_ha`, `r2_ha` | errors in hectares | reported; dominated by a few giant fires |

**Baselines: "how well can you do with no ML?"**

| Baseline | Validation `rmse_log` | Validation `r2_log` | Within ×2 | Within ×10 |
|---|---:|---:|---:|---:|
| Global median | 2.046 | −0.011 | 25.1 % | 71.8 % |
| **Global log-mean** | **2.039** | **−0.005** | 25.0 % | 72.9 % |
| Per-region median | 2.061 | −0.026 | 26.2 % | 72.5 % |
| Per-region log-mean | 2.041 | −0.006 | 24.9 % | 72.5 % |

"Log-mean" = the mean of `log1p(area)`, converted back to hectares. It is exactly what a log-scale model predicts when it learns nothing, so it is the fair zero point for `r2_log`.

**Key finding: knowing the region does not help in later years.**
- On the training years, the per-region baseline explains **5.4 %** of the variance (3.2 % outside anomaly years).
- On 2021–2022 it explains **nothing**: it is slightly *worse* than one global value.
- **Why (verified):** exceptional seasons strike different places each time.
  - Training years: Southern Europe 2003; Australia 2009 and 2019; Indonesia 2015; US West 2020.
  - Validation years: Siberia and Turkey 2021, France 2022. None of these had an exceptional season in training.
  - So a region's past average points the wrong way.
- **What it means for step 5:** the honest pre-fire signal in this dataset may be close to zero out-of-time. Models will be judged against the **global log-mean (validation `rmse_log` 2.039)**. If they cannot beat it, that is the honest result, and the leakage demo will show what a dishonest pipeline would have claimed instead.

**Check it yourself.**

```bash
.venv/bin/python -m pyra.training.run_baselines   # prints the tables, writes reports/split_and_baselines.md
.venv/bin/python -m pytest -q                     # 61 passed
```

> **Defence line:** "I evaluate the way the model would be used: trained on the past, tested on later years. Before any ML I set baselines. Even knowing the region does not help on later years, because exceptional seasons strike different regions each time, and that sets an honest bar for the models."

---

## Step 5: Models: tune, compare, select, save

**What and where.**

| Module | Layer | Responsibility |
|---|---|---|
| `src/pyra/training/models.py` | Application | The 3 candidates (Ridge, Random Forest, XGBoost), their grids, and `build_model()`, which assembles *preprocessing + model + log target* into one object |
| `src/pyra/training/train.py` | Application | The step-5 use case: tune → compare → select → refit → save |
| `src/pyra/evaluation/significance.py` | Evaluation | Cluster bootstrap: is a difference real or luck? |
| `src/pyra/persistence/model_store.py` | Infrastructure | Save/load the model **with its model card**; warns on library-version mismatch |
| `models/pyra_v1.joblib` (not in git) + `models/pyra_v1.model_card.json` (in git) | Artefacts | The trained model and its description |
| `reports/model_selection.md` | Report | Generated comparison table |
| `tests/test_models_and_store.py` | Quality | 16 new tests (77 in total) |

**How one model is built.** Each candidate is ONE scikit-learn object:

```
TransformedTargetRegressor            ← learns on log1p(area), answers in hectares (expm1, clipped at 0)
 └─ Pipeline
     ├─ preprocess  (step 3: sin/cos, hemisphere, scaling / one-hot)
     └─ model       Ridge | RandomForest | XGBoost
```

Saving it saves everything. The API will pass raw inputs and get hectares back. Nothing can be forgotten or computed differently at prediction time.

**The four stages of `python -m pyra.training.train` (12 seconds).**

1. **Tune.** A grid search per candidate, scored with `rmse_log` on the **5 expanding-window folds inside 2001–2020**. Small grids on purpose: about 6,500 rows and a weak signal don't justify a big search.

   | Candidate | Chosen hyperparameters | What it means |
   |---|---|---|
   | Ridge | `alpha = 10` | moderate penalty |
   | Random Forest | `min_samples_leaf = 50`, `max_features = sqrt` | large leaves = very smooth trees |
   | XGBoost | `max_depth = 2`, `min_child_weight = 50`, `learning_rate = 0.03` | the simplest trees in the grid |

   **The tuning itself is a clue:** every model chose its *most cautious* setting. When there is little signal, complexity only fits noise.

2. **Compare on 2021–2022** (years no model has seen), against the four baselines.
3. **Select** the lowest validation `rmse_log`, then **test whether the gain is real** (below).
4. **Refit** the selected configuration on 2001–2022 (7,429 events) and save it with its model card. **The test years 2023–2026 remain untouched.**

**Result: no model beats the baseline.**

| Model | Validation `rmse_log` | Difference vs best baseline | 95 % interval |
|---|---:|---:|---|
| **Ridge (selected)** | 2.038 | −0.001 | [−0.029, +0.031] |
| Global log-mean (best baseline) | 2.039 | — | — |
| XGBoost | 2.043 | +0.004 | [−0.021, +0.034] |
| Random Forest | 2.045 | +0.006 | [−0.020, +0.035] |

Every interval contains 0, so **no candidate is significantly better than predicting one typical value for every fire.** About 25 % of predictions fall within a factor of 2 of the truth, and about 73 % within a factor of 10, for models and baselines alike.

**Why a significance test? (cluster bootstrap)** Ridge "won" by 0.001, a gap that could flip with slightly different events. The bootstrap answers "how much would this difference move by chance?":
1. compute each event's squared log error for the model and for the baseline;
2. 2,000 times, redraw **whole region-years** with replacement and recompute the difference;
3. the middle 95 % of those differences is the confidence interval.

Whole region-years are redrawn, not single fires, because fires in the same region and year share conditions. Treating them as independent would make the interval falsely narrow. **Rule:** a model only "beats" the baseline if the *entire* interval is below 0. The tests prove that a clearly better model passes and that a lucky 0.001 does not.

**Why Ridge is the saved model.**
- It had the lowest validation error, although the difference is not significant.
- It is the simplest and fastest of the three, so it is the right choice when nothing is better.
- Its penalty makes coefficients unique despite the 15 exact dependencies found in step 3.

The model card records `"beats_best_baseline": false`, so the API (step 7) and the dashboard can state honestly what the model is worth.

**The model card (`models/pyra_v1.model_card.json`).** A model is useless, even dangerous, without knowing what it is. The card records:
- the task and its limitations (conditional on a fire; likely synthetic data; median estimate with very large uncertainty);
- the hyperparameters, the input columns with their reasons, and the excluded columns with theirs;
- the **input schema**: the allowed categories and the numeric ranges seen in training, used by the API in step 7 to validate requests;
- the data checksum, training years and cut-off date;
- the full validation comparison and the selection with its interval;
- the library versions and the random seed.

**Verified.**
- The saved model (10.8 KB) reloads and predicts.
- **The same file loads inside the Linux container** and gives the identical prediction (8,956 ha for an August fire in Attica).

**Environment note.** On macOS, XGBoost needs the OpenMP runtime: `brew install libomp` (installed on 19 Dec). The Docker image already includes its Linux equivalent.

**What this result means, and how to present it.** With only information available before ignition (place, landscape, time of year), this dataset gives **no measurable predictive signal for burned area in later years**. Combined with step 4, the reason is clear: the size of fires is driven by *exceptional seasons* that strike different regions each time, which location and calendar cannot anticipate.

This is not a failed project. It is a correctly measured negative result. Step 6 makes it convincing:
- the **leakage demo** shows the near-perfect score a careless pipeline would report;
- the **ablations** test whether `drought_index` or weather add signal (under the stated assumption that they are pre-ignition);
- the **final test-set evaluation** runs once on 2023–2026.

**Check it yourself.**

```bash
.venv/bin/python -m pyra.training.train   # ≈ 12 s; writes models/ and reports/model_selection.md
.venv/bin/python -m pytest -q             # 77 passed
```

> **Defence line:** "I tuned three models on past years only and compared them with simple baselines on later years, with a bootstrap test over region-years. None is significantly better than predicting a typical fire size. With pre-ignition information only, this dataset does not predict burned area, and I can prove it rather than hide it."

---

## Side step: the explained EDA folder (`eda/`)

You asked for a folder you can read later. It holds six short chapters, each answering one question, with figures generated by `eda/make_figures.py`:

| Chapter | Question |
|---|---|
| 01 overview | What is one row, and how clean is the file? |
| 02 target | Why log-transform, and why is R² in hectares a trap? |
| 03 time and place | Hemispheres, the sin/cos date, and the unstable region effect |
| 04 relationships and leakage | Why the best-correlated columns are cheating; drought copies the anomaly flag |
| 05 data cleaning | **What was cleaned, how, and what was deliberately kept** |
| 06 from EDA to model | Each finding → its decision → the file where it lives |

The multivariate R analysis existed only in `.Rhistory`. It is now a script at `eda/r/03_multivariate_analysis.R`, keeping the last version of each block with the code unchanged.

**Two new findings:**
- The R VIF table missed the redundancy between `month` and `day_of_year`, because `day_of_year` was not in the list. With both included, each has a VIF of about **103**.
- **821 of the 1,153 anomaly-year events (71 %) have `drought_index` exactly 1.0**: drought is mostly a copy of the hindsight flag.

**"Did you clean the data?"** Yes, but always in code, never by editing the CSV: 8 future events dropped, 24 leaking columns refused, the mislabelled `season` replaced by sin/cos, a log target, and encoders fitted on the training years only. Extremes were kept on purpose. Full list in `eda/05_data_cleaning.md`.

---

## Step 6: Final evaluation and experiments

**What and where.**

| Module | Layer | Responsibility |
|---|---|---|
| `src/pyra/evaluation/final_evaluation.py` | Evaluation (use case) | Evaluate the saved model **once** on 2023–2026; subgroups; bootstrap; report; record the result in the model card |
| `src/pyra/evaluation/plots.py` | Evaluation | Report figures (matplotlib imported lazily, so the API container doesn't need it) |
| `src/pyra/persistence/model_store.py → update_card()` | Infrastructure | Rewrites the card **without touching the model file** |
| `experiments/run_experiments.py` | Outside `src/`, on purpose | Leakage ladder, random vs by-year split, add-on features (validation years only) |
| `reports/final_evaluation.md`, `reports/experiments.md`, `reports/figures/` | Reports | Generated |
| `tests/test_final_evaluation.py` | Quality | 8 new tests (85 in total), including one proving `src/` never imports `experiments/` |

### 1. Final evaluation on the test years (2023–2026, 1,840 events)

**Rules:**
- The script **refuses** a model whose training years reach into the test period (`ContaminatedTestSetError`).
- The model file is never modified.
- No setting was changed after seeing the results.

The script was run more than once only to fix the wording of the report. It is deterministic, so the numbers were identical every time.

| Test 2023–2026 | Model (Ridge) | Baseline | Difference [95 % interval] |
|---|---:|---:|---|
| `rmse_log` | 2.051 | 2.114 | **−0.064 [−0.114, −0.021]** → significant |
| `r2_log` | 0.047 | −0.013 | |
| within ×2 | 27.6 % | 27.1 % | |
| `r2_ha` | −0.009 | −0.010 | (the R² in hectares trap, as predicted in EDA ch. 2) |
| Anomaly region-years: `bias_log` | −1.38 (about 4 times too small) | −1.60 | |

**Validation said "no gain"; the test says "small but significant gain".** We report both, and the reason is visible in the data:
- in the **test** years, exceptional seasons struck **the same regions as in training** (US West and Australia in 2025, as in 2019–2020), so "this place has had huge fires" pays off;
- in the **validation** years they struck **new regions** (Siberia, Turkey), so it did not.

The improvement is **real but small (4.7 % of variance) and fragile**: it depends on disasters repeating in the same places.

> **Statistically significant ≠ practically important.** Predictions range only from 3,260 to 30,454 ha, while real fires range from 11 ha to 39 M ha.

### 2. Experiment A: the leakage ladder (validation 2021–2022)

| Inputs (cumulative) | `r2_log` |
|---|---:|
| Pre-ignition only (PYRA) | −0.01 |
| + hindsight anomaly flag | 0.09 |
| + during the fire (FRP, duration) | 0.48 |
| + after the fire (severity, evacuations, structures) | 0.78 |
| + emissions | **0.99** |

The same code and tuning, with only the inputs changed. **A 0.99 model is easy to build, and it would be useless**: at prediction time those columns don't exist. This is the strongest slide of the defence.

### 3. Experiment B: random split vs split by year

| Evaluation | `r2_log` |
|---|---:|
| Random 5-fold CV inside 2001–2020 | **+0.09** |
| The same model on 2021–2022 | **−0.18** |
| Model tuned with time-ordered folds, on 2021–2022 | −0.08 |

The random split **inflates the score** and **chooses a more complex model** (depth 4 vs 2), which then does *worse* on the future. The mechanism: fires from the same region-year fall on both sides of a random split, so the model recognises a bad season from its neighbours, which it can never do for a future year.

### 4. Experiment C: add-on features (assumed pre-ignition)

No add-on is significantly better than the core model:
- `region_id`: +0.000;
- weather: slightly worse (+0.002 to +0.003);
- `drought_index`: closest (−0.04 to −0.06), but its interval touches 0, and the EDA shows it mostly copies the anomaly flag.

**Decision: PYRA v1 keeps the core inputs.**

**Check it yourself.**

```bash
.venv/bin/python -m pyra.evaluation.final_evaluation   # ≈ 5 s → reports/final_evaluation.md + card
.venv/bin/python experiments/run_experiments.py        # ≈ 25 s → reports/experiments.md
.venv/bin/python -m pytest -q                          # 85 passed
```

> **Defence line:** "With leaking columns my pipeline scores R² 0.99; with an honest random split, 0.09; honestly, on future years, about 0.05. I report the last one. It is small, it is significant on the test years but not on validation, and I can explain exactly why."

---

## Step 7: The prediction API

**What and where. Clean architecture, one responsibility per layer.**

| Module | Layer | Responsibility |
|---|---|---|
| `src/pyra/api/main.py` | Presentation | HTTP ↔ Python only: routes, status codes, CORS, model loaded once at startup (`lifespan`) |
| `src/pyra/api/schemas.py` | Presentation | Pydantic request and response models: types, ranges, "date **or** day_of_year" |
| `src/pyra/inference/predictor.py` | Application | `BurnAreaPredictor`: category checks, range warnings, region presets, 80 % range. **No web code**, so it is testable and reusable |
| `src/pyra/training/serving_metadata.py` | Application | Builds `models/pyra_v1.serving.json`: 42 region presets and the uncertainty interval. Run automatically at the end of training |
| `src/pyra/persistence/model_store.py` | Infrastructure | + `serving_metadata_path()` / `load_serving_metadata()` |
| `docs/how_the_model_works.md` | Docs | **Inputs, a worked prediction step by step, the response fields, how to call it** |
| `tests/test_api.py` | Quality | 14 tests with FastAPI's `TestClient` (99 in total). `httpx` added to `requirements-dev.txt` |

**Endpoints.**

| Endpoint | What it returns |
|---|---|
| `GET /health` | `{"status": "ok", "model_loaded": true}`. The API starts even without a model, and `/predict` then answers 503 with the command to fix it |
| `GET /model/info` | The model card: inputs with reasons, excluded columns with reasons, training data, selection, **test result**, and a one-sentence `model_quality` |
| `GET /regions` | 42 regions: landscape, typical location, months with recorded fires |
| `POST /predict` | 6 raw inputs → estimate |
| `POST /predict/region` | `region_id` + date → estimate (the landscape is filled in) |

**The inputs (the question you asked).** The model uses **6 values known before a fire**: the date (or day of year), latitude, longitude, continent, climate zone and vegetation type. Each of the 42 regions has exactly one landscape, so in practice **a region and a date are enough**. `docs/how_the_model_works.md` follows one prediction (Attica, 8 August) through every step, from the 6 inputs to 8,956 ha.

**Design decisions.**
1. **The model is loaded once** (FastAPI `lifespan`), not on every request: loading takes about 100 ms, a prediction about 1 ms.
2. **No duplicated preprocessing.** The API passes the raw inputs to the saved pipeline, which does the sin/cos, scaling and one-hot exactly as in training. A second copy of that logic in the API would sooner or later drift (*train/serve skew*).
3. **Two levels of validation.**
   - Pydantic rejects impossible requests (latitude 200, day 400, both or neither of date/day) with **422**.
   - The predictor rejects unknown categories (**422**, listing the allowed values) and unknown regions (**404**).
4. **Warnings, not errors, for extrapolation.** A request outside what the model has seen still gets an answer, labelled as an extrapolation: a location outside the training range, a month with no recorded fire in that region, or a landscape combination that never occurs.
5. **An honest range with every estimate.** The interval comes from **years the model had not seen**: the chosen configuration is refitted on 2001–2020, and the errors on 2021–2022 are measured. 80 % of real fires fell between **0.09× and 18.5×** their estimate. The test years are not used to build it.
6. **Quality shown with the answer.** Each response carries `model_quality` (the test result) and the `limitations`, so the dashboard cannot present the estimate as more than it is.
7. **CORS** lets the dashboard (a different origin, `localhost:3000`) call the API. The origins are configurable with `PYRA_CORS_ORIGINS`.

**Verified.**
- `docker buildx bake --load` built both architectures.
- `docker compose up` → healthy, `/predict/region` works, and the CORS preflight returns 200.
- The same request gives **8,961.3 ha on arm64 and on amd64**.

**Check it yourself.**

```bash
.venv/bin/uvicorn pyra.api.main:app --reload    # http://127.0.0.1:8000/docs
.venv/bin/python -m pytest -q                   # 99 passed
```

> **Defence line:** "The API is a thin layer: validation with Pydantic, then the exact training pipeline loaded once. Every answer carries an 80 % range measured on unseen years, the model's measured quality and its limitations, so no user can mistake it for a forecast."

---

## Step 6b: Run log, over/underfitting diagnostics, confusion matrix, testing guide

You asked how to test the models, whether runs and metrics are logged, and for a confusion matrix, so you can explain how the model was chosen without over- or underfitting.

| Module | Layer | Responsibility |
|---|---|---|
| `src/pyra/tracking/run_log.py` | Infrastructure | **Run log** `runs/`: one folder per run (params, metrics, git commit, data SHA, versions, CSV tables) plus `runs.jsonl` |
| `src/pyra/evaluation/diagnostics.py` | Evaluation | Training vs CV error for the 22 settings, validation and learning curves, fit diagnosis, validation confusion matrix |
| `src/pyra/evaluation/size_classes.py` | Evaluation | Regression "confusion matrix": 4 size classes (1k / 10k / 50k ha) |
| `final_evaluation.py`, `train.py`, `experiments/` | | now also write to the run log; the test report gains a confusion matrix |
| `docs/how_to_test.md` | Docs | **The 5 levels of testing, and the model-choice story** |
| `tests/test_model_behaviour.py`, `tests/test_run_log_and_size_classes.py` | Quality | 11 new tests (110 in total) |

**Testing has five levels.** Each answers a different question:
1. **code**: unit tests;
2. **model behaviour**: properties true for any input;
3. **model choice**: CV, train vs validation error;
4. **final performance**: evaluated once on the test years;
5. **service**: API and Docker.

**The overfitting trap we avoided in the diagnosis.** The first version said "all three models overfit": CV error was about 0.22 above training error. The **baseline**, a constant that cannot overfit, has the *same* gap, all of it from the 2019–2020 folds (exceptional years). That gap is a change between years, not overfitting. The correct measure is the **excess gap** (model gap − baseline gap):

| Setting | Excess gap | |
|---|---:|---|
| XGBoost depth 6, learning rate 0.1 | **+0.51** | overfits strongly (training error 1.52 vs CV 2.25), rejected |
| Random Forest leaf 10 | +0.14 / +0.23 | overfits, rejected |
| **The three chosen settings** | **−0.01 to +0.005** | no overfitting |

**Diagnosis: underfitting from lack of signal, not from a model that is too simple.**
- The chosen models beat the baseline by only about 0.05 in CV.
- The learning curves flatten.
- More complex settings only overfit.

The remedy would be better inputs, not a bigger model.

**The confusion matrix (test years).** The model never predicts "Small" or "Very large". There is still a slight gradient: real very large fires are predicted "Large" 35 % of the time, small ones 14 %. Exact class 37.4 % (baseline 37.3 %), within one class 83.4 % (baseline 77.3 %).

**Behaviour test discovery.** If unexpected columns (severity, emissions) are passed to the raw saved pipeline, it **refuses** with an error rather than using them. The predictor used by the API keeps only the 6 inputs. A test now locks in both behaviours.

**Not retrained.** `return_train_score=True` and run logging were added to training for future runs. The saved model was **not** retrained, so the evaluated model stays exactly the same. The final-evaluation report was regenerated (deterministic, identical numbers) to add the confusion matrix. The card keeps the date of the first evaluation and adds `report_regenerated_at`.

> **Defence line:** "I chose settings by time-ordered CV error, never training error. The diagnostics show the flexible settings overfit, with an excess gap of up to +0.51, and the chosen ones don't. The remaining weakness is underfitting due to lack of signal: the learning curves are flat, so a bigger model wouldn't help, only better inputs would."
