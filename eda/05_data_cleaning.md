# 5. Data cleaning: what was done, and what was not

← [4. Relationships and leakage](04_relationships_and_leakage.md) · next: [6. From EDA to model](06_from_eda_to_model.md) →

## Short answer

**Yes, the data is cleaned, but never by editing the CSV.** Every cleaning rule lives in **code**: it is applied each time the data is loaded, it is tested, and it is documented. The original file stays exactly as it was downloaded, and its SHA-256 fingerprint is checked on every load to prove it.

Why not save a "clean copy"?
- **Reproducibility:** anyone can start from the original file and get exactly the same cleaned data.
- **Traceability:** each decision is a line of code with a reason, not a silent manual edit.
- **Reversibility:** changing a decision means editing one line, not hunting for the original file.

## What the checks found

| Check | Result | Cleaning needed? |
|---|---|---|
| Missing values | 0 | No imputation needed. The R analysis reached the same conclusion. |
| Duplicate rows / duplicate IDs | 0 / 0 | Nothing to remove |
| Wrong types (text in numbers, bad dates) | none | Dates are parsed strictly (`YYYY-MM-DD`); a bad date would stop the pipeline |
| Out-of-range values (negative area, humidity > 100 %, latitude > 90) | none | — |
| `date` agrees with `year`, `month`, `day_of_year` | yes, on every row | — |
| Spelling variants in categories | none | — |

So the file has none of the *usual* problems (holes, duplicates, typos). Its problems are of another kind: **leakage, wrong labels, impossible values, events in the future**.

## The cleaning rules actually applied

| # | Problem | Rule | Where in the code | Rows or columns affected |
|---|---|---|---|---|
| 1 | **Events dated in the future** (after 18 Dec 2026) | Rows dropped | `features/engineering.py → exclude_future_events()` | 8 rows (9,277 → 9,269) |
| 2 | **Leaking columns** (severity, emissions, FRP, duration, evacuations…) | Never given to the model | `domain/feature_policy.py → EXCLUDED` | 24 columns |
| 3 | **Wrong `season` labels** (1,775 events) | Column not used; replaced by sin/cos of the day plus a hemisphere flag | `features/engineering.py` | `season`, `month` |
| 4 | **Fake `enso_phase`** (a sine of the year) | Not used | `feature_policy.py` | 1 column |
| 5 | **Satellite before launch** (2,651 events) | Not a problem for the model: detection columns are excluded anyway (rule 2) | — | — |
| 6 | **Skewed target** | Model trained on `log1p(area)` | `training/models.py → to_log / from_log` | target |
| 7 | **Categories as text** | One-hot encoding, learned on the training years only | `features/preprocessing.py` | 3 columns |
| 8 | **Numbers on different scales** (for Ridge) | Standardised, with means learned on the training years only | `features/preprocessing.py` | 4 numeric inputs (latitude, longitude, doy_sin, doy_cos) |

Rules 7 and 8 matter more than they look. The encoder and the scaler are **fitted on 2001–2020 only**, then applied unchanged to later years. If they were fitted on all the data, the test years would quietly influence the preprocessing: a mild form of leakage.

## What was deliberately NOT cleaned

| Candidate | Decision | Why |
|---|---|---|
| **Extreme fires** (102 over 1 M ha) | **Kept** | They are the most important fires. The log transform limits their weight, and results are reported with and without them. |
| **The impossible fire** (212 % of Washington) | **Kept and documented** | Deleting it would hide a data-quality problem instead of reporting it. Removing *one* row we dislike, but not the next one, would be arbitrary. |
| **IQR "outliers"** (from the R analysis) | **Kept** | On a heavy-tailed variable, IQR flags hundreds of normal large fires as "outliers". Your R analysis already chose log1p over deletion. |
| **Uniform-looking weather** | Kept in the file, not used in the main model | It can't be "fixed": we don't know the true values. |
| **Anomaly-year events** | Kept | Excluding them would make the model look better on an easier problem. |

## How to check it yourself

```bash
.venv/bin/python -m pyra.data.loader         # loads, validates, prints the warnings
.venv/bin/python -m pytest tests/test_validation.py -q   # each check tested on deliberately broken data
```

Expected output: `Validation: PASSED (0 errors, 1 warning)`. The warning is the 8 future-dated events that rule 1 removes.
