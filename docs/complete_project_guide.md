# PYRA: Forest Intelligence. The complete project guide

*Everything we did, why we did it, and how each piece of code works, written for a first machine-learning project.*

**How to read this guide.** It is long on purpose, so read it in pieces. Part A explains the ideas, Part B the data, Part C the code (every function), Part D the results, Part E the defence. Words in **bold** are terms you should be able to explain out loud. If you only have 30 minutes, read `docs/study_guide.md` first.

---

## Table of contents

- **Part A: The ideas**
  - 1. The project in one page
  - 2. Machine-learning vocabulary, explained simply
- **Part B: The data**
  - 3. The dataset
  - 4. What the exploratory analysis (EDA) showed
  - 5. How we chose the 6 input features
  - 6. Data cleaning
- **Part C: The code, function by function**
  - 7. The architecture: how the code is organised
  - 8. Configuration and data loading
  - 9. Data validation
  - 10. The feature policy
  - 11. Feature engineering and preprocessing
  - 12. Splitting the data by time
  - 13. Metrics: how we measure errors
  - 14. Baselines: the "dumb" reference
  - 15. The three models
  - 16. Training: tuning, comparing, selecting
  - 17. Significance testing (the bootstrap)
  - 18. Saving the model and its "ID card"
  - 19. Final evaluation on the test years
  - 20. The experiments (what the wrong choices would do)
  - 21. Diagnostics: overfitting, underfitting, confusion matrix
  - 22. The run log
  - 23. Serving predictions: predictor and API
  - 24. Tests
  - 25. Docker
- **Part D: Results**
  - 26. All the important numbers in one place
- **Part E: The defence**
  - 27. The story to tell
  - 28. Questions the jury may ask, with answers
  - 29. Limitations and what comes next
  - 30. Command cheat sheet
  - 31. Glossary of library functions used
  - 32. Project timeline (git history)

---

# Part A: The ideas

## 1. The project in one page

**The question.** *"If a wildfire starts at this place, on this date, how many hectares is it likely to burn?"*

**The data.** A table of **9,277 wildfire events** (2001–2026, 42 regions, 25 countries), one row per fire, 39 columns.

**The problem type.** **Regression**: the answer is a number (hectares), not a category.

**The key rule.** We may only use information that is **known before the fire starts**. Most columns describe the fire after it happened (its duration, its emissions, the evacuations), so using them would be cheating. That leaves **6 inputs**: day of year, latitude, longitude, continent, climate zone, vegetation type.

**What we built.**
1. A **data audit**: what each column is, what is wrong with the data, what can be used.
2. An **exploratory analysis** (EDA) in R and Python.
3. A clean, tested **training pipeline** in Python: 3 models compared fairly.
4. An honest **evaluation**: trained on the past, tested on the future, compared with a simple baseline, with a significance test.
5. **Experiments** showing what the wrong choices would have produced.
6. A **FastAPI web service** that serves predictions, with an uncertainty range and warnings.
7. **Docker** images that run on Intel/AMD and Apple Silicon computers.

**The result.** With the 6 honest inputs, the best model (**Ridge**) explains **4.7 %** of the variation in burned area on the test years. That is small but statistically significant. With the cheating columns the same pipeline would score **R² = 0.99**, which looks perfect and would be useless in practice.

**The message.** The value of PYRA is the **method**: no leakage, testing on the future, honest uncertainty, and clear documentation. The dataset is very likely **synthetic**, so PYRA is a methodological demonstration, not a real-world forecasting tool.

---

## 2. Machine-learning vocabulary, explained simply

| Term | Simple explanation | In PYRA |
|---|---|---|
| **Feature** (input) | A piece of information given to the model | latitude, vegetation type… |
| **Target** (label, output) | What we want to predict | `burn_area_hectares` |
| **Model** | A formula with adjustable numbers that turns features into a prediction | Ridge, Random Forest, XGBoost |
| **Training** (fitting) | Adjusting those numbers so predictions match known examples | `model.fit(X, y)` |
| **Prediction** (inference) | Using the trained model on new inputs | `model.predict(X)` |
| **Regression** | Predicting a number | hectares |
| **Classification** | Predicting a category | (not our task, but we built a "size class" view) |
| **Training set** | Examples the model learns from | fires of 2001–2020 |
| **Validation set** | Examples used to *choose* between models | fires of 2021–2022 |
| **Test set** | Examples used *once*, at the end, to measure final performance | fires of 2023–2026 |
| **Cross-validation (CV)** | Repeating train/validate several times on different slices to get a more reliable score | 5 time-ordered folds inside 2001–2020 |
| **Hyperparameter** | A setting chosen *before* training that controls how complex the model is | Ridge `alpha`, tree `max_depth` |
| **Overfitting** | The model memorises the training examples, including their noise: great on training data, bad on new data | like memorising old exam answers |
| **Underfitting** | The model doesn't capture the pattern: bad on training *and* new data | like not studying |
| **Baseline** | A deliberately simple predictor any real model must beat | "always predict the typical size" |
| **Data leakage** | Giving the model information it wouldn't have at prediction time | using a fire's emissions to predict its area |
| **Metric** | A number that measures how good predictions are | `rmse_log`, `r2_log` |
| **Pipeline** | A chain of steps (prepare data → model) saved as one object | sklearn `Pipeline` |
| **Feature engineering** | Creating better inputs from raw ones | day of year → sine and cosine |
| **Encoding** | Turning text categories into numbers | "Europe" → a 0/1 column |
| **Scaling** | Putting numbers on comparable scales | latitude and longitude → mean 0, std 1 |

**The most important idea of the whole project:** a model must be judged on data it has **never seen**, under the **same conditions** as real use. Everything we built follows from that.

---

# Part B: The data

## 3. The dataset

**File:** `Data/wildfire_events.csv`. 9,277 rows × 39 columns, no missing values, no duplicates. Its SHA-256 fingerprint (`c2daba4a…`) is checked every time it is loaded, which proves the file was never modified.

**One row = one fire that happened.** There are no rows for "a place and a day *without* a fire". So:
- ✅ we can estimate **how big a fire gets, given that it started**;
- ❌ we **cannot** predict **whether** a fire will start.

**The 39 columns by group:**

| Group | Columns |
|---|---|
| Identifier | `event_id` |
| Time | `date`, `year`, `month`, `day_of_year`, `season` |
| Place | `region_id`, `region_name`, `country`, `continent`, `latitude`, `longitude` |
| Landscape | `climate_zone`, `vegetation_type` |
| Weather | `air_temp_celsius`, `relative_humidity_pct`, `wind_speed_kmh`, `wind_direction` |
| Drought / climate | `drought_index`, `enso_phase`, `climate_anomaly_year` |
| The fire itself | `burn_area_hectares` (**target**), `burn_area_km2`, `fire_radiative_power_mw`, `severity`, `fire_duration_days`, `contained` |
| Cause and detection | `human_caused`, `detection_satellite`, `detection_confidence` |
| Emissions | `co2_`, `co_`, `ch4_`, `pm25_`, `pm10_emissions_tonnes` |
| Consequences | `structures_threatened`, `structures_destroyed`, `evacuation_orders`, `people_evacuated` |

**Is the data real? Probably not.** The provenance investigation (`reports/dataset_provenance.md`) found:
- no documented source;
- rows ordered as a loop (year → region);
- **300 fires dated after the file was last saved**;
- `enso_phase` is an exact sine wave and doesn't match the real NOAA ENSO record;
- 2,651 detections by satellites not yet launched;
- `severity` follows an exact rule on 100 % of rows;
- one fire burned **212 % of Washington State**;
- the weather values are spread almost perfectly evenly between round limits.

**Conclusion:** we treat it as a **synthetic teaching dataset**. The methods are real; conclusions about real wildfires are not.

## 4. What the exploratory analysis (EDA) showed

The EDA was done in **R** (univariate, bivariate and multivariate analysis) and completed in **Python**. The full explained version is in `eda/`, in 6 chapters with figures.

**4.1 The target is extremely skewed.**
- The median fire is 7,790 ha, but the mean is 91,184 ha, 12 times more, because a few giant fires pull it up.
- The **largest 1 % of fires hold 52 % of all burned area**.
- Skewness is 31.7; after `log1p` it drops to 0.12, almost symmetric. So the models learn on **`log(1 + area)`**.

**4.2 The columns most related to burned area are cheating.**
- Spearman correlation with log area: CO₂ emissions 0.98, evacuations 0.68, fire power (FRP) 0.66, structures 0.55, anomaly flag 0.30.
- These are **consequences** of the fire, not causes.
- `severity` is *computed from* the area: the audit reproduced it exactly with a threshold rule.

**4.3 Columns known before the fire are almost unrelated to area.**
- Weather: ρ = 0.007, −0.001, −0.004.
- Calendar and coordinates: |ρ| ≤ 0.06.
- Region explains only 5.5 % of the variance (η² = 0.055).

**4.4 Drought is a copy of the anomaly flag.**
- 821 of the 1,153 fires in "anomaly years" (71 %) have `drought_index` exactly 1.0.
- Within normal or anomaly years, drought has no relationship with area (ρ 0.01 / 0.06).

**4.5 Time columns are redundant.**
- `month` and `day_of_year` have ρ = 0.99 and a VIF of about 103 each.
- `season` is wrong for 1,775 Southern-Hemisphere fires.
- So we keep one representation: day of year as a circle.

**4.6 Region and continent are nested.** The R `alias()` analysis found exact dependencies: each region has exactly one continent, climate zone and vegetation type. Plain linear regression can't give unique coefficients in that case, so we use **Ridge**.

**4.7 Exceptional seasons cluster at the end.**
- Anomaly-year fires are 8 % of the training years, 17 % of validation and 25 % of test.
- So the test years are *harder* than the past.

## 5. How we chose the 6 input features

Each column had to pass **one test**: *"At prediction time, before ignition, would I know this value?"*

```
38 columns (all except the target)
 ├─ 17 describe the fire or its damage  ──────────────────────► NO (leakage)
 │     severity, fire_duration_days, fire_radiative_power_mw, contained, burn_area_km2,
 │     5 emissions, evacuation_orders, people_evacuated, structures_threatened,
 │     structures_destroyed, detection_satellite, detection_confidence, human_caused
 ├─  2 are fake or written afterwards  ───────────────────────► NO
 │     enso_phase (sine wave), climate_anomaly_year (hindsight label)
 ├─  5 are duplicates or an ID  ──────────────────────────────► NO (redundant)
 │     month, season, region_name, country, event_id
 ├─  6 have unknown measurement timing  ──────────────────────► tested separately (step 6)
 │     air_temp_celsius, relative_humidity_pct, wind_speed_kmh, wind_direction,
 │     drought_index, region_id
 ├─  2 are used to split the data by time  ───────────────────► date, year
 └─  6 are known before the fire  ────────────────────────────► THE MODEL INPUTS
       day_of_year, latitude, longitude, continent, climate_zone, vegetation_type
```

**Why not wind and weather, which matter in real life?**
1. We don't know whether they were measured **before** or **during** the fire. During would be leakage.
2. We **tested them anyway** as if they were forecasts: no gain (2.038 → 2.041, slightly worse), because in this dataset weather has no relationship with fire size and looks randomly generated.

With real data recorded before ignition, they would be the first features to add.

**The proof that the rule matters** (experiment A, the "leakage ladder"):

| Inputs | R² (log scale) on 2021–2022 |
|---|---:|
| The 6 honest inputs | −0.01 |
| + anomaly flag (hindsight) | 0.09 |
| + fire power, duration (during the fire) | 0.48 |
| + severity, evacuations, structures (after the fire) | 0.78 |
| + emissions | **0.99** |

## 6. Data cleaning

**Yes, the data was cleaned, but always in code, never by editing the CSV.** The file stays exactly as downloaded (checked by fingerprint), so anyone can reproduce everything.

**What the checks found:** no missing values, no duplicates, no type errors, no impossible ranges, no spelling variants. The usual cleaning problems were absent. The real problems were of another kind:

| Problem | What we did | Where |
|---|---|---|
| 8 fires dated in the future (after 18 Dec 2026) | removed | `exclude_future_events()` |
| 24 columns that leak or are redundant | never given to the model | `feature_policy.py` |
| Wrong `season` labels | not used; replaced by sin/cos of the day + a hemisphere flag | `engineering.py` |
| Fake `enso_phase` | not used | `feature_policy.py` |
| Skewed target | trained on `log1p(area)` | `models.py` |
| Text categories | one-hot encoding, learned on training years only | `preprocessing.py` |
| Different number scales | standardisation, learned on training years only | `preprocessing.py` |

**What was deliberately kept:**
- the 102 fires over 1 million ha, including the impossible one;
- the IQR "outliers" (your R analysis already chose log1p over deleting them).

Deleting extreme values would hide the hardest cases. Instead, results are reported **with and without** fires over 1 M ha.

---

# Part C: The code, function by function

## 7. The architecture: how the code is organised

The code follows **clean architecture**: each folder has **one responsibility**, and the important rules don't depend on technical details.

```
src/pyra/
├── config.py              settings: paths, years, random seed
├── domain/                THE RULES (no technical code)
│   └── feature_policy.py      which column may be used, and why
├── data/                  READING THE DATA
│   ├── loader.py              open the CSV safely
│   └── validation.py          check it is what we expect
├── features/              PREPARING INPUTS
│   ├── engineering.py         sin/cos of the day, hemisphere flag
│   └── preprocessing.py       scaling and encoding
├── training/              BUILDING MODELS
│   ├── dataset.py             load → validate → clean (single entry point)
│   ├── split.py               split by years; time-ordered CV folds
│   ├── baselines.py           simple reference predictors
│   ├── run_baselines.py       step 4 script
│   ├── models.py              the 3 candidate models
│   ├── train.py               step 5 script: tune → compare → select → save
│   └── serving_metadata.py    region presets + uncertainty range for the API
├── evaluation/            MEASURING
│   ├── metrics.py             error measures
│   ├── significance.py        "is the difference real or luck?"
│   ├── final_evaluation.py    the one-time test on 2023–2026
│   ├── diagnostics.py         overfitting / underfitting analysis
│   ├── size_classes.py        confusion matrix by fire size
│   ├── plots.py               figures
│   └── report.py              Markdown tables
├── persistence/           SAVING
│   └── model_store.py         save/load model + its card
├── tracking/              REMEMBERING
│   └── run_log.py             one record per run in runs/
├── inference/             USING THE MODEL
│   └── predictor.py           a prediction, with checks and warnings
└── api/                   THE WEB SERVICE
    ├── schemas.py             what a request/response looks like
    └── main.py                the endpoints
```

Next to `src/`:
- `tests/`: 110 automated tests;
- `experiments/`: rule-breaking demonstrations, never imported by `src/`;
- `eda/`: the explained EDA;
- `reports/`: generated results;
- `models/`: the saved model;
- `runs/`: the run log;
- `docs/`: documentation.

**The life of the data, from file to prediction:**

```
CSV ─► load_raw_dataset() ─► validate_dataset() ─► exclude_future_events()
    ─► chronological_split() ─► [train 2001–2020 | validation 2021–2022 | test 2023–2026]
    ─► model_inputs() picks the 6 columns
    ─► Pipeline: add_engineered_features() → scale/encode → Ridge   (on log1p(area))
    ─► tune() with expanding_window_folds() → compare() with baselines → select()
    ─► save_model() + model card ─► final_evaluation (once, on the test years)
    ─► BurnAreaPredictor ─► FastAPI /predict ─► dashboard
```

## 8. Configuration and data loading

### `config.py`

Holds every setting in one place, so nothing is hidden inside other files:
- `BACKEND_ROOT = Path(__file__).resolve().parents[2]`: the project folder, found **from the code file's own location**. Python can therefore be started from any folder (terminal, tests, Docker) and still find the data;
- `TARGET_COLUMN = "burn_area_hectares"`;
- `EVENT_DATE_CUTOFF = 2026-12-18`: fires after this date are treated as impossible;
- `TRAIN_YEARS = (2001, 2020)`, `VALIDATION_YEARS = (2021, 2022)`, `TEST_YEARS = (2023, 2026)`;
- `RANDOM_SEED = 42`: makes random operations repeatable;
- `CORS_ORIGINS`: which websites may call the API (the dashboard).

**`get_data_path()`** returns where the CSV is. If the environment variable `PYRA_DATA_PATH` is set, it uses that; otherwise it uses `Data/wildfire_events.csv`. *Why:* you can point to another copy of the data without changing code (Docker uses this).

### `data/loader.py`

- **`file_sha256(path)`** computes the file's **fingerprint**, a 64-character code that changes if even one byte changes. It reads the file in small chunks so it never needs much memory. *Why:* it proves the original data was never modified.
- **`load_raw_dataset(path=None)`** reads the CSV with pandas (`pd.read_csv`) and converts the `date` column into real dates with a strict format (`YYYY-MM-DD`). If the file doesn't exist, it raises **`DatasetNotFoundError`** with a clear message saying where it looked and how to fix it.
- **`main()`** is what runs with `python -m pyra.data.loader`: it prints the path, the size, the date range and the fingerprint, then runs the validation.

## 9. Data validation

### `data/validation.py`

**Why:** a model trained on silently broken data gives silently wrong answers. Validation stops the pipeline *before* training if the data isn't what we expect.

**`validate_dataset(df, sha256=None)`** runs every check and returns a **`ValidationReport`**. It contains two kinds of **`ValidationIssue`**:
- **errors**: the data breaks an assumption, so training must stop;
- **warnings**: known problems that later steps handle.

The checks (small private functions starting with `_check_`):

| Function | What it checks |
|---|---|
| `_check_columns` | all 39 expected columns are present, and **every column has a role in the feature policy** (a new, unknown column stops the pipeline) |
| `_check_types` | numbers are numbers, text is text, dates are dates |
| `_check_missing_values` | no empty cells |
| `_check_ranges` | values are possible: latitude −90..90, longitude −180..180, month 1..12, day 1..366, year 1900..2100, area > 0 |
| `_check_unique_ids` | no two rows have the same `event_id` |
| `_check_date_consistency` | `date` agrees with `year`, `month`, `day_of_year` |
| `_check_known_issues` | warns about the 8 future-dated events |
| `_check_checksum` | warns if the fingerprint differs from the expected one |

`ValidationReport` methods:
- `errors()` / `warnings()`: lists of issues;
- `is_valid()`: True if there are no errors;
- `summary()`: a readable text;
- `raise_if_errors()`: stops with a **`DataValidationError`** if anything is wrong.

On our data the result is: **PASSED, 0 errors, 1 warning** (the 8 future events).

## 10. The feature policy

### `domain/feature_policy.py`

**This is the most important file of the project.** It lists **every column** with a **role** and a **written reason**:
- `TARGET`: the column we predict;
- `CORE_INPUTS`: the 6 inputs of the main model;
- `ABLATION_INPUTS`: 6 columns allowed only in clearly labelled side experiments (weather, drought, region_id);
- `SPLIT_COLUMNS`: `date`, `year` (used to split by time, not as inputs);
- `EXCLUDED`: 24 columns, each with its reason (for example `"severity": "Exactly derived from the target…"`).

Functions:
- **`model_inputs(extra_inputs=())`** returns the list of columns a model may receive: the 6 core inputs plus any allowed ablation inputs. If you ask for a forbidden column (for example `severity`), it **raises `FeaturePolicyViolation`**. *Why:* leakage can't happen through a typo or a hurried experiment.
- **`role_of(column)`** returns the role of one column.
- **`classified_columns()`** lists all columns the policy knows.
- **`_check_policy_is_consistent()`** runs when the file is imported and fails if a column was given two roles by mistake.

## 11. Feature engineering and preprocessing

### `features/engineering.py`: creating better inputs

- **`exclude_future_events(df, cutoff)`** removes fires dated after the cut-off (9,277 → 9,269 rows). It returns a new table and never modifies the original.
- **`cyclical_day_of_year(day_of_year)`** turns the day (1–366) into **two numbers on a circle**:
  `doy_sin = sin(2π · day / 365)` and `doy_cos = cos(2π · day / 365)`.
  *Why:* as a plain number, 31 December (365) and 1 January (1) look 364 days apart. On the circle they are neighbours, as in reality. You need both sine and cosine to know where you are on the circle (like the x and y of a clock hand).
- **`southern_hemisphere_flag(latitude)`** gives 1 if latitude < 0, else 0. *Why:* August is summer in Greece but winter in Australia, so the model needs to know which side of the equator a fire is on to read the date correctly.
- **`add_engineered_features(X)`** applies both: it adds `doy_sin`, `doy_cos`, `is_southern_hemisphere` and removes `day_of_year`.
- **`engineered_feature_names(...)`** tells scikit-learn the names of the new columns (a technical requirement so the output keeps readable column names).

### `features/preprocessing.py`: making inputs model-ready

**`build_preprocessor(input_columns, model_family)`** builds an *unfitted* preparation pipeline:

```
raw inputs ──► engineer (sin/cos, hemisphere) ──► encode ──► numbers ready for a model
```

The **encode** step is a scikit-learn **`ColumnTransformer`**, which applies a different treatment to each kind of column:

| Column kind | `"linear"` family (Ridge) | `"tree"` family (Random Forest, XGBoost) |
|---|---|---|
| numbers (latitude, longitude, doy_sin, doy_cos) | **`StandardScaler`**: subtract the mean, divide by the standard deviation | unchanged (trees don't care about scale) |
| hemisphere flag | unchanged | unchanged |
| categories (continent, climate, vegetation) | **`OneHotEncoder(drop="first")`**: one 0/1 column per category, minus one | `OneHotEncoder`: one 0/1 column per category |

- **One-hot encoding**: "Europe" becomes `continent_Europe = 1` and all other continent columns 0. Models need numbers, and this avoids pretending that categories have an order.
- **`drop="first"`** for Ridge: dropping one column per group avoids the "dummy-variable trap", where columns add up to each other exactly (the dependency found by R `alias()`).
- **`handle_unknown="ignore"`**: a category never seen in training becomes all zeros instead of crashing.
- **Fitted on the training years only.** The scaler's means and the list of categories are learned from 2001–2020 and then reused unchanged. Otherwise the future would leak into the preparation.

Result: 56 model columns for Ridge, 59 for the tree models.

## 12. Splitting the data by time

### `training/dataset.py`

**`load_modelling_dataset()`** is the **single starting point** for every script: load → validate (stop on errors) → remove future events. Every step uses exactly the same data.

### `training/split.py`

- **`chronological_split(df, train_years, validation_years, test_years)`** returns a **`DataSplit`** with three tables: `train`, `validation` and `test`. It refuses overlapping year ranges and refuses to leave rows unassigned. `DataSplit.summary()` shows the years, sizes and share of anomaly-year fires.

  | Set | Years | Fires | Role |
  |---|---|---:|---|
  | train | 2001–2020 | 6,476 | learn and tune |
  | validation | 2021–2022 | 953 | choose the model |
  | test | 2023–2026 | 1,840 | final measurement, **once** |

  *Why by year and not randomly?* In real use, the model predicts the **future** from the **past**. Fires of the same region and year are similar, so a random split lets the model "peek" at almost-identical fires and inflates the score. Experiment B measured this: random split +0.09, real future −0.18.

- **`expanding_window_folds(years, first_validation_year=2016, ...)`** creates the **time-ordered cross-validation** folds used for tuning:

  | Fold | Train on | Validate on |
  |---|---|---|
  | 1 | 2001–2015 | 2016 |
  | 2 | 2001–2016 | 2017 |
  | 3 | 2001–2017 | 2018 |
  | 4 | 2001–2018 | 2019 |
  | 5 | 2001–2019 | 2020 |

  The training window *expands*, and validation is always **after** training, never before.

## 13. Metrics: how we measure errors

### `evaluation/metrics.py`

**`regression_metrics(y_true_ha, y_pred_ha)`** takes the true and predicted areas in hectares and returns 9 numbers:

| Metric | Meaning | Good value |
|---|---|---|
| **`rmse_log`** ★ | typical error on the log scale (root mean squared error of `log1p`). **The main metric.** An error of 2 means "off by a factor of about e² ≈ 7" | lower |
| `mae_log` | average absolute error on the log scale | lower |
| **`r2_log`** | share of the variation explained, on the log scale. 0 = no better than the average; 1 = perfect; negative = worse than the average | higher |
| **`within_factor_2`** | share of predictions between half and double the truth | higher |
| `within_factor_10` | share between a tenth and ten times the truth | higher |
| `median_ae_ha` | median error in hectares (the giants don't distort it) | lower |
| `mae_ha`, `rmse_ha`, `r2_ha` | errors in hectares | reported but **never used to choose**: a single 39 M ha fire dominates them |

*Why the log scale?* Being 1,000 ha off matters for a 500 ha fire, not for a 5 million ha one. On the log scale, "twice too big" costs the same for both.

## 14. Baselines: the "dumb" reference

### `training/baselines.py`

A **baseline** is a predictor so simple it needs no machine learning. A model is only useful if it beats it.

- **`GlobalBaseline(statistic)`** predicts **the same value for every fire**: the median of the training fires (`"median"`) or the average on the log scale (`"log_mean"`). `fit()` computes that value; `predict()` repeats it.
- **`GroupBaseline(group_column="region_id", statistic)`** predicts **the typical value of the fire's region**, and falls back to the global value for an unknown region.

### `training/run_baselines.py`

- **`baseline_models()`** returns the 4 baselines.
- **`score_baselines(split)`** fits each on train and scores it on train and validation.
- Writes `reports/split_and_baselines.md`.

| Baseline | Validation `rmse_log` |
|---|---:|
| Global log-mean (**the best**) | **2.039** |
| Per-region log-mean | 2.041 |
| Global median | 2.046 |
| Per-region median | 2.061 |

**Surprise:** knowing the region does *not* help in later years. Exceptional seasons strike different regions each time.

## 15. The three models

### `training/models.py`

**`to_log(area)` / `from_log(z)`.** `to_log` = `log(1 + area)`; `from_log` = `exp(z) − 1`, clipped so an area is never negative.

**The candidates**, created by **`candidate_models(seed)`**, each a **`Candidate`** (name, family, estimator, grid of settings):

**1. Ridge regression (linear).** It computes `prediction = intercept + w₁·x₁ + w₂·x₂ + …`, a weighted sum of the inputs. Training finds the weights *w* that make predictions closest to the truth, **plus a penalty** on large weights controlled by **`alpha`**. *Why the penalty:* it keeps the weights small and stable, and makes them unique when inputs are redundant (continent ↔ region). Larger alpha means a simpler model. Grid: alpha ∈ {0.1, 1, 10, 100}.

**2. Random Forest.** It builds **300 decision trees**. Each tree is a series of yes/no questions ("is vegetation = eucalyptus? is latitude < 30?") ending in a prediction. Each tree is trained on a random sample of the data with random subsets of features, and the forest **averages** them. Averaging many different trees reduces their individual mistakes.
- **`min_samples_leaf`**: the minimum number of fires in each final "leaf". Larger means simpler, smoother trees.
- **`max_features`**: how many features each split may consider.
- Grid: min_samples_leaf ∈ {10, 50, 200} × max_features ∈ {sqrt, 0.5}.

**3. XGBoost (gradient boosting).** It also uses trees, but builds them **one after another**: each new small tree tries to correct the errors of the trees before it (300 trees, each using 80 % of rows and columns).
- **`max_depth`**: how many questions per tree. Larger means more complex.
- **`learning_rate`**: how much each tree corrects. Smaller is more careful.
- **`min_child_weight`**: the minimum amount of data per leaf.
- Grid: learning_rate ∈ {0.03, 0.1} × max_depth ∈ {2, 4, 6} × min_child_weight ∈ {10, 50}.

**`build_model(candidate, input_columns)`** assembles everything into **one object**:

```
TransformedTargetRegressor        ← trains on log1p(area), answers in hectares
 └─ Pipeline
     ├─ "preprocess" = build_preprocessor(...)
     └─ "model"      = Ridge | RandomForest | XGBoost
```

- **`TransformedTargetRegressor`** (scikit-learn) applies `to_log` to the target before training and `from_log` to predictions after. You give it hectares and get hectares back.
- **`Pipeline`** chains preparation and model, so `fit` and `predict` always run both, in the same order.

*Why one object?* When it is saved, the preparation is saved with it. The API can't forget a step or do it differently (no **train/serve skew**).

**`Candidate.search_grid()`** renames the settings with the prefix scikit-learn needs to reach inside the nested object (`regressor__model__alpha`).

## 16. Training: tuning, comparing, selecting

### `training/train.py`

Run with `python -m pyra.training.train` (about 12 seconds).

- **`rmse_log(y_true, y_pred)`** is the main metric as a function, and **`RMSE_LOG_SCORER`** wraps it for scikit-learn (`make_scorer(..., greater_is_better=False)`). Scikit-learn always *maximises* scores, so the error is used with a minus sign.

- **`tune(candidate, train, inputs)`** is **hyperparameter tuning** with **`GridSearchCV`**:
  1. for every combination of settings in the grid (22 in total over the 3 models),
  2. train and validate on each of the 5 time-ordered folds,
  3. average the validation error,
  4. keep the combination with the **lowest average validation error**,
  5. retrain it on all of 2001–2020 (`refit=True`).

  `return_train_score=True` also records the **training error**, used to diagnose overfitting (section 21). `n_jobs=-1` uses all processor cores.

- **`compare(searches, split, inputs)`** scores the 3 tuned models and the 4 baselines on **2021–2022** (validation). For each model it runs a **bootstrap** test against the best baseline (section 17).

- **`select(comparison)`** picks the model with the lowest validation `rmse_log`. It only counts as "beating the baseline" if the **whole 95 % interval** of the difference is below zero.

- **`input_schema(data, inputs)`** records what the model accepts: the allowed categories and the numeric ranges seen in training. The API uses it to validate requests.

- **`build_model_card(...)`** writes the model's **ID card** (section 18).

- **`main()`** runs everything. The chosen configuration is **retrained on 2001–2022** (7,429 fires) and saved. The test years are still untouched. It also logs the run and builds the serving metadata.

**Result on 2021–2022:**

| Model | Chosen settings | Validation `rmse_log` | vs best baseline (95 % interval) |
|---|---|---:|---|
| **Ridge** ✔ | alpha = 10 | **2.038** | −0.001 [−0.029, +0.031] |
| XGBoost | depth 2, lr 0.03, min_child_weight 50 | 2.043 | +0.004 |
| Random Forest | leaf 50, sqrt | 2.045 | +0.006 |
| Best baseline | — | 2.039 | — |

**Why Ridge:**
- all three are statistically equal;
- Ridge is the simplest;
- its effects can be explained one by one.

## 17. Significance testing (the bootstrap)

### `evaluation/significance.py`

**The question:** Ridge beat the baseline by 0.001. Is that real, or luck?

**`bootstrap_rmse_log_difference(y_true, pred_model, pred_reference, groups, n_resamples=2000)`**:
1. Compute each fire's squared log error, for the model and for the reference.
2. 2,000 times: draw **region-years** at random, *with replacement* (some twice, some not at all), and recompute the difference in `rmse_log`.
3. The middle 95 % of those 2,000 differences is the **95 % confidence interval**.

Reading it:
- the difference is model − reference, so negative means the model is better;
- the model is **significantly** better only if the **whole interval is below 0**.

*Why region-years and not single fires?* Fires of the same region and year share conditions, so they aren't independent. Resampling single fires would make the interval falsely narrow. This is a **cluster bootstrap**.

**`region_year_groups(df)`** creates the cluster label, for example `"aus_nsw|2019"`.

## 18. Saving the model and its "ID card"

### `persistence/model_store.py`

- **`save_model(model, card)`** writes `models/pyra_v1.joblib` (the trained model, saved with **joblib**) and `models/pyra_v1.model_card.json` (its description).
- **`load_model()`** reads both back. It raises **`ModelNotFoundError`** with the command to fix it if training hasn't run, and **warns** if the scikit-learn version differs from the one used for training.
- **`update_card(card)`** rewrites only the card (used to add the test result) and **never touches the model file**.
- **`serving_metadata_path()` / `load_serving_metadata()`** handle the API's extra file (region presets and the uncertainty range).
- **`model_paths()`** gives the two file paths for a version.

**The model card** (`models/pyra_v1.model_card.json`) is the model's ID card:
- the task, intended use and **limitations**;
- the chosen model and its settings;
- the inputs with their reasons, and the excluded columns with theirs;
- the input schema;
- the data fingerprint, training years and cut-off;
- the full validation comparison;
- the selection result with its interval;
- the **test result** (added in step 6);
- the library versions and random seed.

*Why:* a model without a description is dangerous. Nobody knows what it can be trusted for.

## 19. Final evaluation on the test years

### `evaluation/final_evaluation.py`

Run with `python -m pyra.evaluation.final_evaluation`. It measures the saved model **once** on 2023–2026, years never used for any decision.

- **`check_model_never_saw_test_years(card)`** refuses to run (**`ContaminatedTestSetError`**) if the model's training years reach into the test period.
- **`evaluate()`** loads the model, refits the baseline on 2001–2022, predicts the 1,840 test fires and computes:
  - **`metrics_by_group()`**: the metrics for every subgroup returned by **`subgroups()`** (all, normal years, anomaly years, without fires > 1 M ha, each continent, each year; groups under 30 fires are skipped);
  - **`bias_log()`**: the average signed error on the log scale (negative = predictions too small);
  - the bootstrap test, and the size-class confusion matrix.
- **`write_figures()`**, **`build_report()`** → `reports/final_evaluation.md`.
- **`record_in_card()`** writes the result into the model card. The original evaluation date is kept; only `report_regenerated_at` changes.

**Result:**

| Test 2023–2026 | Model | Baseline |
|---|---:|---:|
| `rmse_log` | 2.051 | 2.114 |
| `r2_log` | **0.047** | −0.013 |
| within ×2 | 27.6 % | 27.1 % |
| Difference [95 % interval] | **−0.064 [−0.114, −0.021]**, significant | |
| Anomaly years: bias | −1.38 (predicts about 4× too small) | −1.60 |

**Why did validation say "no gain" but test say "small gain"?**
- In the test years, disasters struck the **same regions** as in training (US West and Australia in 2025, as in 2019–2020), so "this place has big fires" paid off.
- In 2021–2022 they struck **new** regions (Siberia, Turkey).

The gain is real but **fragile**. Both results are reported, and nothing was changed after seeing the test.

## 20. The experiments (what the wrong choices would do)

### `experiments/run_experiments.py`

This file **deliberately breaks the rules** to measure what the rules protect against. It lives outside `src/`, and a test checks that `src/` never imports it. It only uses the validation years.

- **`leakage_ladder(split)`** adds forbidden columns step by step: −0.01 → 0.09 → 0.48 → 0.78 → **0.99**.
- **`random_vs_chronological(split)`** compares the same model judged by a random split and by a time split:
  - random 5-fold CV: **+0.09**;
  - the same model on 2021–2022: **−0.18**;
  - the random split also chose a more complex model (depth 4 vs 2).
- **`add_on_features(split)`** tests region_id, drought and weather on top of the 6 inputs. **None gives a significant gain.** Drought comes closest, but its interval touches 0 and it copies the anomaly flag.

## 21. Diagnostics: overfitting, underfitting, confusion matrix

### `evaluation/diagnostics.py`

Run with `python -m pyra.evaluation.diagnostics`. It uses the training and validation years only, and doesn't touch the saved model.

**The idea.** Compare the **training error** (on data the model learned from) with the **validation error** (on data it didn't see):

| Training error | Validation error | Diagnosis |
|---|---|---|
| low | much higher | **overfitting** |
| high | about the same, near the baseline | **underfitting / no signal** |
| lower | close, and below the baseline | **good fit** |

**The trap we found.** Even the baseline, a constant that *cannot* overfit, has a validation error 0.22 above its training error, because the 2019 and 2020 folds are disaster years. That part of the gap is "the future is harder than the past", not overfitting. So:

**excess gap = (model validation − model training) − (baseline validation − baseline training)**

The functions:
- **`baseline_folds(train)`**: the baseline's training and validation error per fold;
- **`all_settings(searches, baseline_gap)`**: the 22 settings with their training error, CV error, gap and excess gap;
- **`curve(search, parameter)`**: error along one setting, for the **validation curves**;
- **`learning(search, ...)`**: error as the amount of training data grows (**learning curves**, using scikit-learn's `learning_curve`);
- **`diagnose(excess_gap, cv_error, baseline_cv)`**: turns the numbers into a verdict;
- **`run()`**, **`write_figures()`**, **`build_report()`** → `reports/model_diagnostics.md`.

**Results:**

| Setting | Training | Validation (CV) | Excess gap | Verdict |
|---|---:|---:|---:|---|
| XGBoost, depth 6, lr 0.1 | 1.519 | 2.250 | **+0.51** | strong overfitting, rejected |
| Random Forest, leaf 10 | 1.727 | 2.176 | +0.23 | overfitting, rejected |
| **Ridge, alpha 10 (chosen)** | 1.948 | 2.162 | **−0.01** | no overfitting |
| XGBoost, depth 2 (chosen) | 1.933 | 2.154 | −0.002 | no overfitting |
| Random Forest, leaf 50 (chosen) | 1.931 | 2.159 | +0.005 | no overfitting |
| Baseline | 1.992 | 2.215 | 0 | reference |

**Conclusion:**
- **Overfitting was avoided**: settings are chosen on validation error, which automatically rejects the ones that memorise.
- The models **underfit for lack of signal**. They beat the baseline only slightly, and the learning curves flatten, so more data of the same kind wouldn't help and bigger models only overfit. Only better inputs would help.

### `evaluation/size_classes.py`: a confusion matrix for regression

A **confusion matrix** counts, for each true class, how often each class was predicted. It belongs to classification, so we group areas into 4 **size classes** using the dataset's own thresholds:

- **`size_class(area)`** gives 0 (< 1,000 ha), 1 (1,000–10,000), 2 (10,000–50,000) or 3 (> 50,000);
- **`size_confusion(y_true, y_pred)`** builds the counts table (rows = true, columns = predicted);
- **`class_summary(confusion)`** gives the exact-class rate, the within-one-class rate and how many classes were ever predicted;
- **`confusion_markdown(confusion)`** formats it for the reports.

**Test years:**

| true ↓ / predicted → | Small | Medium | Large | Very large |
|---|---:|---:|---:|---:|
| Small | 0 % | 86 % | 14 % | 0 % |
| Medium | 0 % | 82 % | 18 % | 0 % |
| Large | 0 % | 74 % | 26 % | 0 % |
| Very large | 0 % | 65 % | 35 % | 0 % |

The model never predicts the extremes: it gives typical sizes. A small gradient exists (14 % → 35 % "Large"), which is the 4.7 % signal. Exact class 37.4 % (baseline 37.3 %), within one class 83.4 % (baseline 77.3 %).

## 22. The run log

### `tracking/run_log.py`

**Why:** reports are overwritten each time a script runs. A log keeps the **history**. This is "experiment tracking" (what MLflow does), kept as plain files.

- **`log_run(kind, params, metrics, tables)`** creates `runs/<date-time>_<kind>/` containing `run.json` (settings, metrics, **git commit**, **data fingerprint**, library versions) and CSV tables, then appends one line to `runs/runs.jsonl`.
- **`git_commit()`** returns the current code version, with `-dirty` if there were uncommitted changes.
- **`read_runs()`** lists all runs as a table.

Training, diagnostics, the final evaluation and the experiments all write to it.

## 23. Serving predictions: predictor and API

### `training/serving_metadata.py`

- **`region_presets(history)`**: for each of the 42 regions, its continent, climate, vegetation, typical latitude and longitude (median), and the months in which it has recorded fires.
- **`validation_residual_interval(card, train, validation)`**: the **uncertainty range**. It refits the chosen model on 2001–2020, predicts 2021–2022, and takes the 10th and 90th percentiles of `log(real) − log(predicted)`. Result: 80 % of real fires fell between **0.087× and 18.5×** their estimate. The test years are not used.
- **`build_serving_metadata()`** / **`main()`** write `models/pyra_v1.serving.json`.

### `inference/predictor.py`: the prediction itself, without web code

**`BurnAreaPredictor`** loads the model, card and serving metadata **once**.
- **`predict(inputs)`**:
  1. `_check_categories()` refuses unknown values (**`UnknownCategoryError`**);
  2. `_range_warnings()` warns if a number is outside the training range;
  3. it warns if the continent/climate/vegetation combination never existed;
  4. it runs the saved pipeline on the 6 inputs;
  5. it returns a **`Prediction`**: estimate, range low/high, inputs used, warnings.
- **`predict_for_region(region_id, day)`** fills in the 6 inputs from a region preset, and warns if the month has no recorded fire there (**`UnknownRegionError`** for a wrong id).
- **`day_of_year(date)`** converts a date to its day number.

*Why separate from the API?* It can be tested and reused without a web server, and the API stays thin.

### `api/schemas.py`: what requests and answers look like (Pydantic)

**Pydantic** checks each request **before** it reaches the model. Wrong types, missing fields or impossible values are refused with a **422** error naming the field.
- **`_WhenMixin`**: give *either* `date` *or* `day_of_year`, not both or neither (`exactly_one_of_date_or_day`). `resolved_day_of_year()` returns the day number.
- **`PredictRequest`**: the 6 raw inputs, with latitude limited to −90..90 and longitude to −180..180.
- **`RegionPredictRequest`**: `region_id` + date.
- **`EstimateRange`**, **`PredictionResponse`**: the shape of the answer (estimate, range, inputs used, region, warnings, model version, model quality, limitations).

### `api/main.py`: the web service (FastAPI)

- **`lifespan()`** loads the model **once at startup**, not at every request. If the model is missing, the API still starts, and `/predict` explains how to train (status 503).
- **CORS** lets the dashboard, a different website, call the API.
- The endpoints:

| Function | Endpoint | Returns |
|---|---|---|
| `root()` | `GET /` | name, version, link to docs |
| `health()` | `GET /health` | `{"status": "ok", "model_loaded": true}` |
| `model_info()` | `GET /model/info` | the model card + `model_quality` + uncertainty range |
| `regions()` | `GET /regions` | the 42 region presets |
| `predict()` | `POST /predict` | estimate from the 6 raw inputs |
| `predict_region()` | `POST /predict/region` | estimate from region + date |

- **`to_response()`** builds the JSON answer; **`model_quality(card)`** writes one sentence summarising the test result.
- **Swagger** (`/docs`) is generated automatically by FastAPI from these functions and schemas.

**Example request and answer:**

```json
POST /predict
{"date": "2026-08-10", "latitude": 37.7882, "longitude": 23.1096,
 "continent": "Europe", "climate_zone": "Mediterranean", "vegetation_type": "Maquis/Pine"}

→ {"estimate_hectares": 8961.3,
   "range": {"low_hectares": 783.7, "high_hectares": 165675.6, "coverage": 0.8, ...},
   "warnings": [], "model_quality": "On unseen years 2023–2026 the model is slightly better than ...", ...}
```

**How a prediction is computed inside (Attica, 8 August):**

| Step | What happens |
|---|---|
| 1. Engineering | day 220 → `doy_sin` −0.601, `doy_cos` −0.799; hemisphere 0 |
| 2. Scaling | latitude 38 → +0.720 (distance from the training mean in standard deviations), etc. |
| 3. Encoding | `continent_Europe` = 1, `climate_zone_Mediterranean` = 1, `vegetation_type_Maquis/Pine` = 1 |
| 4. Ridge sum | 8.644 (start) − 0.071 (lat) − 0.026 (lon) + 0.028 + 0.091 (date) + 0.125 (Europe) + 0.085 (Mediterranean) + 0.225 (Maquis/Pine) = **9.100** |
| 5. Back to hectares | e^9.100 − 1 ≈ **8,956 ha** |

**What the model learned** (multiplication of the estimate, all else equal): Eucalyptus Forest ×2.46, Oceania ×1.96, Conifer Forest ×1.63, Southern Hemisphere ×1.19, Grassland/Fynbos ×0.62. Changing one input moves the answer only a little, and that is normal.

## 24. Tests

**110 automated tests** in `tests/`. Run them with `.venv/bin/python -m pytest -q`.

| File | What it proves |
|---|---|
| `test_config_and_loader.py` | the data is found from any folder; clear error when missing; the path override works |
| `test_validation.py` | each check catches deliberately broken data |
| `test_features.py` | the policy refuses leaking columns; 31 Dec ≈ 1 Jan; the scaler is fitted on training rows only; an unknown category doesn't crash |
| `test_split_metrics_baselines.py` | splits never overlap; the folds are time-ordered; metrics are correct |
| `test_models_and_store.py` | each model fits and predicts positive areas; save/load round trip; bootstrap behaviour |
| `test_final_evaluation.py` | refuses a contaminated model; subgroups; `src/` never imports `experiments/` |
| `test_model_behaviour.py` | the saved model is deterministic and cyclical; leaking values never influence it; the range contains the estimate |
| `test_api.py` | every endpoint; 422/404 errors; warnings; CORS |
| `test_run_log_and_size_classes.py` | the run log and the confusion matrix |

**Five levels of testing** (`docs/how_to_test.md`):
1. code;
2. model behaviour;
3. model choice (CV);
4. final test;
5. service (API, Docker).

## 25. Docker

**Why:** Docker packages the code, Python and every library into one **image**, so it runs the same on any machine.

- **`Dockerfile`**, **multi-stage**:
  - stage 1 installs the libraries;
  - stage 2 copies only what's needed to run;
  - it runs as a non-root user (`pyra`) for security;
  - it has a **health check** on `/health`;
  - it uses `xgboost-cpu` to avoid about 200 MB of unused GPU code.
- **`compose.yaml`**:
  - runs the API on port 8000;
  - the data folder is mounted **read-only**, and the models folder is mounted (not copied into the image);
  - its `x-bake` section builds **two architectures**: `linux/amd64` (Intel/AMD PCs and servers) and `linux/arm64` (Apple Silicon Macs).
- **Verified:** the same request gives **8,961.3 ha** on both architectures.

```bash
docker compose up --build -d      # start
docker compose down               # stop
docker buildx bake --load         # build both architectures
```

---

# Part D: Results

## 26. All the important numbers in one place

| What | Number |
|---|---|
| Fires in the dataset | 9,277 (9,269 after removing 8 future-dated) |
| Columns used as model inputs | **6** of 38 |
| Target skewness, before → after log1p | 31.7 → 0.12 |
| Largest 1 % of fires' share of the burned area | 52 % |
| Split | train 6,476 / validation 953 / test 1,840 |
| Settings tried | 22 (Ridge 4, Random Forest 6, XGBoost 12) |
| Selected model | **Ridge, alpha = 10** |
| Validation: model vs baseline | 2.038 vs 2.039 → not significant |
| **Test: model vs baseline** | **2.051 vs 2.114, difference −0.064 [−0.114, −0.021] → significant** |
| **Test R² (log scale)** | **0.047** (4.7 % of variation explained) |
| Test predictions within ×2 of the truth | 27.6 % (baseline 27.1 %) |
| Test size class exact / within one class | 37.4 % / 83.4 % |
| 80 % uncertainty range | estimate × 0.087 to × 18.5 |
| Leakage ladder (R² log) | −0.01 → 0.09 → 0.48 → 0.78 → 0.99 |
| Random split vs real future (R² log) | +0.09 vs −0.18 |
| Worst overfitting (excess gap) | +0.51 (XGBoost depth 6), rejected |
| Chosen settings' excess gap | −0.01 to +0.005 (no overfitting) |
| Automated tests | 110, all passing |

**Reports to show:**
- `reports/model_selection.md`;
- `reports/final_evaluation.md`;
- `reports/experiments.md`;
- `reports/model_diagnostics.md`;
- figures in `reports/figures/` and `eda/figures/`.

---

# Part E: The defence

## 27. The story to tell (3 minutes)

1. **The goal.** Estimate how large a wildfire could become, before it starts.
2. **The audit.** I first checked what each column really is. Most describe the fire *after* it happened, and many signs show the data is synthetic.
3. **The rule.** Only information known before ignition: 6 inputs. A policy file in the code enforces it.
4. **The method.** Learn on the past (2001–2020), choose on 2021–2022, test once on 2023–2026, always against a simple baseline, with a significance test.
5. **The result.** A small but significant gain on the test years (4.7 %). The same pipeline with leaking columns would claim 0.99. I show both.
6. **The diagnosis.** No overfitting (the complex settings were rejected). Underfitting comes from lack of signal, not from the model.
7. **The product.** A FastAPI service in Docker that returns an estimate, an honest range, warnings and the model's limitations.
8. **Next.** Real data (NASA FIRMS, ERA5 weather before ignition), MLflow, CI.

## 28. Questions the jury may ask, with answers

1. **Why only 6 features?** Only those are known before a fire. The others describe the fire or its consequences, and using them is leakage: 0.99 on paper, useless in practice.
2. **Why not wind and temperature?** Their measurement time is undocumented, so they could be leakage. I tested them anyway: no gain, because in this dataset weather is unrelated to fire size.
3. **Isn't a weak model a failure?** No. It is a correctly measured result. A high score built on leakage would be the real failure.
4. **Why the log?** Areas range from 4 ha to 39 M ha. The log makes errors relative and stops a few giants dominating.
5. **Why not a random split?** Fires of the same region and year are similar, so a random split lets the model peek. I measured it: +0.09 random vs −0.18 on the real future.
6. **How did you avoid overfitting?** Settings were chosen on validation folds after the training years. The flexible settings that memorised (excess gap up to +0.51) were rejected automatically.
7. **Is your model underfitting?** Yes, from lack of signal. The learning curves are flat and more complex models only overfit. Better inputs would help, not a bigger model.
8. **Why Ridge and not XGBoost?** Statistically they are equal. Ridge is simpler and its effects are explainable one by one. The penalty also handles the nested categories found by `alias()`.
9. **What is the bootstrap?** Resampling region-years 2,000 times to see how much the difference could change by chance. The model only counts as better if the whole 95 % interval is below zero.
10. **Why did validation and test disagree?** Disasters hit the same regions as in training during the test years, but new regions during validation. The gain depends on that, so it is fragile, and I report both.
11. **What is a confusion matrix for regression?** I grouped areas into 4 size classes. The model never predicts the extremes: it gives typical sizes.
12. **Can it predict fire occurrence?** No. The data has no "no-fire" examples.
13. **Is the data real?** Very probably synthetic: exact rules, impossible values, future dates. I present the method, not real-world claims.
14. **What does the range mean?** On years the model hadn't seen, 80 % of real fires fell between 0.09× and 18.5× their estimate.
15. **Why FastAPI and Docker?** FastAPI validates inputs (Pydantic) and documents itself (Swagger). Docker makes it run the same everywhere, on Intel and Apple processors.
16. **How do you avoid train/serve differences?** The preparation is saved inside the model pipeline, so the API runs exactly the training steps.
17. **What is in the model card?** The limitations, inputs and exclusions with reasons, the data fingerprint, the validation and test results, and the library versions.
18. **How is the project reproducible?** Fixed seed, data fingerprint checked on load, pinned library versions, the run log with git commits, Docker.

## 29. Limitations and what comes next

**Limitations:**
- the dataset is very likely synthetic;
- weather and drought timing is unknown;
- there are only fires, no non-fire examples;
- the signal is small (4.7 %) and fragile;
- the estimates are typical sizes, not forecasts of one fire.

**Next steps:**
1. **Real data:**
   - NASA FIRMS / MODIS burned areas for the fires;
   - ERA5 weather recorded the day before ignition;
   - real ENSO (NOAA ONI) and pre-season drought indices.
2. **Fire occurrence:** add non-fire places and days, to predict *whether* a fire starts.
3. **MLOps:**
   - MLflow for experiment tracking;
   - GitHub Actions to run the tests on every push;
   - DVC for data versioning;
   - monitoring of the API in production.
4. **The dashboard:** connect it to the API (next step).

## 30. Command cheat sheet

```bash
cd "/Users/MAC/Desktop/emsi/4iir/Machine Learning/Project/PYRA — Forest Intelligence Backend"

.venv/bin/python -m pyra.data.loader                  # load + validate the data
.venv/bin/python eda/make_figures.py                  # regenerate EDA figures
.venv/bin/python -m pyra.training.run_baselines       # split + baselines
.venv/bin/python -m pyra.training.train               # tune, select, save the model (~12 s)
.venv/bin/python -m pyra.evaluation.final_evaluation  # one evaluation on 2023–2026
.venv/bin/python -m pyra.evaluation.diagnostics       # over/underfitting
.venv/bin/python experiments/run_experiments.py       # leakage, split, add-ons
.venv/bin/python -m pytest -q                         # 110 tests

.venv/bin/uvicorn pyra.api.main:app --reload          # API → http://127.0.0.1:8000/docs
docker compose up --build -d                          # API in Docker
```

## 31. Glossary of library functions used

| Library | Function / class | What it does, simply |
|---|---|---|
| **pandas** | `pd.read_csv` | reads a CSV into a table (DataFrame) |
| | `df.groupby(...)` | groups rows (for example per region) to compute statistics |
| | `df.isna()`, `df.duplicated()` | finds missing values and duplicate rows |
| | `pd.concat` | stacks tables (for example train + validation) |
| **NumPy** | `np.log1p`, `np.expm1` | log(1 + x) and its inverse exp(x) − 1 |
| | `np.sin`, `np.cos` | the circle encoding of the date |
| | `np.quantile`, `np.percentile` | the uncertainty range; the bootstrap interval |
| | `np.random.default_rng` | a random generator with a fixed seed (repeatable) |
| **scikit-learn** | `Pipeline` | chains steps so `fit`/`predict` always run them all |
| | `ColumnTransformer` | applies different preparation to different columns |
| | `FunctionTransformer` | turns our own function (`add_engineered_features`) into a pipeline step |
| | `StandardScaler` | rescales numbers to mean 0, std 1 |
| | `OneHotEncoder` | turns categories into 0/1 columns |
| | `Ridge` | linear regression with a penalty on large weights |
| | `RandomForestRegressor` | an average of many decision trees |
| | `TransformedTargetRegressor` | trains on a transformed target (log), answers in the original unit |
| | `GridSearchCV` | tries every setting combination with cross-validation and keeps the best |
| | `make_scorer` | turns our metric into something GridSearchCV can use |
| | `KFold`, `cross_val_predict` | the random split, used only in experiment B |
| | `learning_curve` | error as the training size grows |
| | `clone` | a fresh, untrained copy of a model |
| | `.fit(X, y)` / `.predict(X)` | train / predict, the same two verbs for every model |
| **XGBoost** | `XGBRegressor` | gradient-boosted trees |
| **joblib** | `joblib.dump` / `joblib.load` | saves / loads a trained model to/from a file |
| **FastAPI** | `FastAPI(...)`, `@app.get`, `@app.post` | creates the web service and its endpoints |
| | `HTTPException` | returns an error code (404, 422, 503) with a message |
| | `CORSMiddleware` | allows the dashboard's website to call the API |
| | `TestClient` | calls the API inside tests, without a real server |
| **Pydantic** | `BaseModel`, `Field`, `model_validator` | describes and checks the shape of requests and answers |
| **pytest** | `pytest.raises`, fixtures, `skipif` | checks that errors happen; shares set-up; skips when a model is missing |
| **matplotlib** | `plt.subplots`, `savefig` | draws and saves the figures |

## 32. Project timeline (git history)

| Step | Commit | What |
|---|---|---|
| Audit + provenance | (before git) | `reports/dataset_audit.md`, `reports/dataset_provenance.md` |
| 1 | `00193a3` | repository set up, requirements, README |
| 2 | `c6a183e` | config, feature policy, loader, validation |
| 2b | `72a669a` | Docker (multi-architecture), compose, API skeleton, build log |
| 3 | `72bcc3d` | feature engineering, preprocessing |
| 4 | `fd58ace` | chronological split, metrics, baselines |
| 5 | `0096c2d` | 3 models, tuning, bootstrap selection, model card |
| EDA | `f0413e5` | explained EDA folder, 9 figures, rebuilt R script |
| 6 | `a963c09` | final test evaluation, experiments |
| 7 | `9442374` | prediction API |
| 6b | `0ce7163` | run log, diagnostics, confusion matrix, testing guide |
| docs | `d303a4d` | study guide |

**The other documents:**
- `docs/study_guide.md`: short version;
- `docs/build_log.md`: step-by-step log;
- `docs/how_the_model_works.md`: one prediction in detail;
- `docs/how_to_test.md`: testing and model choice;
- `docs/workmap.md`: the plan;
- `eda/`: the analysis;
- `reports/`: the results.
