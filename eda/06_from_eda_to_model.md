# 6. From EDA to model: every finding and the decision it caused

← [5. Data cleaning](05_data_cleaning.md) · [EDA index](README.md)

The point of an EDA is not the charts. It is **the decisions they justify**. This table is the bridge between the analysis and the code, and a good slide for the defence.

| # | EDA finding | Evidence | Decision | Where it lives |
|---|---|---|---|---|
| 1 | Each row is a fire; no "no-fire" rows | Ch. 1 | Regression of area **given** a fire. No fire-occurrence claims. | README, model card, API description |
| 2 | Target skew 31.7; top 1 % = 52 % of area | Ch. 2, fig. 1 | Train on `log1p(area)`; main metric `rmse_log` | `training/models.py`, `evaluation/metrics.py` |
| 3 | R² in hectares is dominated by about 10 fires | Ch. 2 | Report it, never select on it; add "within ×2 / ×10" | `evaluation/metrics.py` |
| 4 | Emissions, evacuations, FRP, severity are consequences of the fire | Ch. 4, fig. 4–5 | Excluded, each with a written reason; the code refuses them | `domain/feature_policy.py` |
| 5 | `climate_anomaly_year` is hindsight | Ch. 3–4, fig. 7 | Not an input; used only to **split the results** | `feature_policy.py`, step 6 |
| 6 | `drought_index` mostly copies the anomaly flag | Ch. 4, fig. 6 | Not in the main model; tested as a labelled add-on | step 6 ablations |
| 7 | Weather has ρ ≈ 0 and generated-looking bounds | Ch. 4, fig. 8 | Not in the main model; tested as an add-on | step 6 ablations |
| 8 | month ≈ day_of_year (VIF 103); `season` mislabelled | Ch. 3 | One sin/cos encoding of the date | `features/engineering.py` |
| 9 | Seasons are opposite by hemisphere | Ch. 3, fig. 2 | `is_southern_hemisphere` flag | `features/engineering.py` |
| 10 | Region, continent and climate are nested (R `alias()`) | Ch. 4 | Ridge instead of plain Linear Regression | `training/models.py` |
| 11 | Region effect small (η² 0.055) and unstable (r 0.38) | Ch. 3, fig. 3, 9 | `region_id` not in the core set; per-region baseline as a reference | `training/baselines.py` |
| 12 | Exceptional seasons cluster in later years | Ch. 3, fig. 7 | **Split by year**, never randomly; report anomaly vs normal years | `training/split.py`, step 6 |
| 13 | Fires in the same region-year share conditions | audit §7 | Bootstrap over **region-years**, not single fires | `evaluation/significance.py` |
| 14 | Events in the future, impossible values | Ch. 1, 5 | Drop the 8 future events; keep and flag extremes | `features/engineering.py` |
| 15 | Many signs of synthetic generation | Ch. 1 | Present PYRA as a **method demonstration**, not a real predictor | README, model card, slides |

## What the EDA predicted, and what the model confirmed

The EDA said: *before ignition, almost nothing in this file relates to burned area*. Step 5 measured exactly that. The best model (Ridge) beats predicting one typical value for every fire by **0.001** on the log scale, with a 95 % interval of [−0.029, +0.031]: **no significant difference**.

The EDA and the model agree. That consistency is the strongest argument you have at the defence: the result is not a bug, it is what the data contains.

> **Defence line:** "My EDA showed that the columns correlated with burned area are all consequences of the fire, and that pre-ignition columns carry almost no signal. The model confirmed it with a significance test. I'd rather show an honest null result than a 0.97 R² built on leakage."
