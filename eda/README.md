# PYRA: Exploratory Data Analysis, explained

This folder is the **readable version of the EDA**: what we looked at, what we found, and **what each finding changed in the model**. The R analysis (in `../../EDA/`) is the original work. These chapters gather it, complete it with Python, and connect every result to a decision.

> Read the chapters in order. Each one takes 5–10 minutes. Every number comes from code, never from memory, and you can regenerate every figure.

## Reading order

| # | Chapter | The question it answers |
|---|---|---|
| 1 | [Dataset overview](01_dataset_overview.md) | What is one row? What columns exist, and how clean is the file? |
| 2 | [The target: burned area](02_target_burned_area.md) | Why log-transform? Why is R² in hectares a trap? |
| 3 | [Time and place](03_time_and_place.md) | When and where do fires happen? Why sin/cos instead of `month` and `season`? |
| 4 | [Relationships and leakage](04_relationships_and_leakage.md) | Which columns "predict" the target, and why most of them are cheating |
| 5 | [Data cleaning](05_data_cleaning.md) | What was cleaned, what was not, and why the CSV itself was never changed |
| 6 | [From EDA to model](06_from_eda_to_model.md) | Each finding → the decision it caused → the file where it lives |

## Files

| Path | What it is |
|---|---|
| `make_figures.py` | Generates every figure in `figures/` and prints the numbers quoted in the chapters. It only reads the CSV. |
| `figures/` | 9 PNG figures used by the chapters |
| `r/03_multivariate_analysis.R` | Your multivariate R analysis, **rebuilt from `.Rhistory`**: it was never saved as a script. Only the last version of each block is kept, and the code is unchanged. |

```bash
.venv/bin/python eda/make_figures.py    # ≈ 10 s; works from any folder
```

## Where the original R work lives

| Analysis | Location (relative to the `Project/` folder) | Content |
|---|---|---|
| Univariate | `EDA/univariate analysis/` (`PYRA_analysis.Rmd`, `scripts/01–05`) | descriptive statistics, missing values, IQR outliers, log1p, Q-Q plots |
| Bivariate | `EDA/Bivariate analysis/` (`02_bivariate_analysis.R`, EN/FR Rmd) | Spearman correlations, weather vs area, area by region, vegetation and season |
| Multivariate | `EDA/Multivariate analysis/` (`.Rhistory` only) → now `eda/r/03_multivariate_analysis.R` | Spearman matrix, VIF, `alias()` exact dependencies |

## Five findings to remember

1. **The target is extremely skewed**: the largest 1 % of fires hold 52 % of all burned area. The model works on `log1p(area)`.
2. **The columns that correlate best with area are consequences of the fire**, not causes: emissions (ρ ≈ 0.97), evacuations, FRP, severity (an exact rule). Using them is leakage.
3. **Before ignition, almost nothing correlates with area**: weather ρ ≈ 0, calendar ρ ≈ 0, location η² ≈ 0.05.
4. **The only real signal is the "exceptional season" flag**, which is known only in hindsight. Drought is mostly a copy of it: 71 % of anomaly events have `drought_index` exactly 1.0.
5. **The dataset is very likely synthetic**: exact rules, clean bounds, impossible values. The EDA describes *this dataset*, not real wildfires.
