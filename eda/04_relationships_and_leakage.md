# 4. Relationships and leakage

← [3. Time and place](03_time_and_place.md) · next: [5. Data cleaning](05_data_cleaning.md) →

## Which numeric columns move with burned area?

![Spearman correlation of every numeric column with log burned area](figures/fig04_correlation_with_target.png)

> **Spearman ρ** measures whether two variables rise together *in rank order*. It isn't fooled by the skew of the target, which is why the R bivariate analysis used it. Since it is based on ranks, it is the same for area and log(area).

The chart splits cleanly in two.

**🟧 Orange: strongly related, but known only during or after the fire.**

| Column | ρ | Why it is related | Why it cannot be used |
|---|---:|---|---|
| CO₂, CO, CH₄, PM2.5, PM10 emissions | 0.96–0.98 | **computed as area × a factor per hectare** | it is the target in disguise |
| Evacuation orders, people evacuated | ≈ 0.67 | derived from `severity`, which comes from area | consequence of the fire |
| Fire radiative power (FRP) | 0.66 | measured by satellite **while it burns** | does not exist before ignition |
| Structures threatened or destroyed | 0.55 / 0.33 | consequence | after the fire |
| `climate_anomaly_year` | 0.30 | a list of famous disaster seasons | written in hindsight |

**🟦 Blue: plausibly known before the fire, but almost unrelated to area.**
- Weather, calendar and coordinates all have |ρ| ≤ 0.06.
- `drought_index` (0.16) is the only blue bar of any size. It is explained just below.

**This chart is the whole problem of the project in one image.** Every column that "predicts" burned area well is a consequence of the burned area.

## Leakage: what it is, illustrated by `severity`

![Severity as a rule on burned area and FRP](figures/fig05_severity_is_derived_from_target.png)

**Data leakage** = the model is given information it would not have at prediction time. Its test score then looks excellent, and it fails in real use.

`severity` is the clearest example. The colours fall into **rectangular blocks** cut by the dotted lines, which is the signature of a rule, not of a measurement. The audit reproduced the label exactly on **100.00 % of rows**:

```
severity = the higher of  class(area: 1,000 / 10,000 / 50,000 ha)
                     and  class(FRP: 200 / 800 / 2,000 MW)
```

Giving `severity` to the model would mean giving it the answer, in coarse form. The R bivariate chart "burned area by severity" is therefore **not a finding**: of course "Extreme" fires are larger, because they are *defined* as larger.

How PYRA prevents leakage:
- `src/pyra/domain/feature_policy.py` lists **every column** with a role and a written reason;
- `model_inputs()` **refuses** any excluded column, so leakage cannot happen through a typo;
- a column with no role stops validation.

## Drought: a copy of the anomaly flag

![Drought vs burned area, by anomaly status](figures/fig06_drought_only_matters_through_anomaly_years.png)

`drought_index` has ρ = 0.16 overall. Split by the anomaly flag, it looks different:

| Group | ρ(drought, log area) |
|---|---:|
| Normal region-years | **0.01** |
| Anomaly region-years | **0.06** |

Within each group, drought has **no slope**. The overall correlation exists only because anomaly years have both high drought and large fires. The vertical orange strip at the right edge is telling: **821 of the 1,153 anomaly events (71 %) have `drought_index` exactly 1.0**, the maximum. A real drought index would not stack at its cap like that; it looks generated *from* the anomaly flag.

This is **Simpson's-paradox-like confounding**: a third variable (the anomaly flag) creates a correlation between two others. It is the main thing that correlations alone miss and multivariate analysis catches.

**Decision:** `drought_index` is not in the main model. Its measurement timing is undocumented, and its signal is the hindsight flag. Step 6 tests it as an explicitly labelled add-on.

## Weather: no relationship at all

![Weather vs burned area](figures/fig08_weather_vs_burned_area.png)

- Temperature, humidity and wind are **flat clouds**: ρ = 0.007, −0.001, −0.004.
- The values stop at clean round bounds: temperature exactly 20–45 °C, humidity 5–35 %, wind 5–60 km/h. Humidity and wind are almost perfectly **uniform**, which real weather never is.
- In real life, hot, dry, windy days drive large fires. **In this dataset, weather was apparently drawn at random**, independently of the fire.

**Decision:** excluded from the main model (timing unknown, no signal). Step 6 tests them as an add-on to *show* they add nothing.

## Multicollinearity (R multivariate analysis)

| Finding | What it means | Effect on PYRA |
|---|---|---|
| `alias()` found **exact linear dependencies** among region, continent and climate zone | Each region belongs to exactly one continent and one climate zone, so some dummy columns are sums of others | Linear Regression coefficients are not unique. **Ridge** (a small penalty) makes them unique. Confirmed in Python: 57 encoded columns but only rank 42; only 37 distinct landscape combinations |
| month ↔ day_of_year: ρ 0.99, VIF ≈ 103 | Duplicate information | One cyclical encoding of the date only |
| Other numeric VIFs ≈ 1–1.7 | No numeric redundancy | — |

**Remember:** VIF says whether columns are *redundant with each other*. It says **nothing** about whether a column is useful or leaking. `severity` would have a perfectly fine VIF.
