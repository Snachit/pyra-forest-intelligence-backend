# 2. The target: `burn_area_hectares`

← [1. Overview](01_dataset_overview.md) · next: [3. Time and place](03_time_and_place.md) →

![Distribution of burned area, raw and after log1p](figures/fig01_target_distribution.png)

## What the left panel shows

On a normal scale, **almost every fire sits in the first bar**. A few giant fires stretch the axis to 39 million hectares.

| Statistic | Value |
|---|---:|
| Minimum | 3.9 ha |
| 25 % of fires are below | 2,033 ha |
| **Median** (half the fires are smaller) | **7,790 ha** |
| Mean | 91,184 ha |
| 75 % below | 32,796 ha |
| 90 % below | 120,003 ha |
| 99 % below | 1,143,457 ha |
| Maximum | 39,125,447 ha |
| Fires over 1 million ha | 102 |
| Fires over 10 million ha | 11 |

**The mean is 12 times the median.** When that happens, the mean describes almost no real fire. It is pulled up by a handful of giants:
- the **largest 1 %** of fires (92 events) account for **52 %** of all hectares burned;
- the **10 largest fires** alone account for **24 %**.

Skewness is **31.7**. A symmetric distribution has 0.

## Why we transform it: `log1p`

The right panel shows `log1p(area) = log(1 + area)`:
- skewness drops from 31.7 to **0.12**, almost symmetric;
- each step of 1 on this scale multiplies the area by about 2.7 (*e*): a log value of 6.9 is about 1,000 ha, and 11.5 is about 100,000 ha.

Three reasons to train on the log:

1. **Errors become relative.** Being off by 1,000 ha matters for a 500 ha fire, not for a 5 million ha one. On the log scale, "twice too big" costs the same for both.
2. **The giants stop dominating.** On raw hectares, the 10 largest fires would decide almost everything the model learns.
3. **Many models work better on a symmetric target**, especially Ridge.

We use `log1p` rather than `log` so that an area of 0 would still work (log(0) is undefined). The R analysis used `log10(x + 1)`; the base changes nothing except the scale of the axis.

**Back to hectares:** `area = exp(prediction) − 1`. One subtlety is worth knowing for the defence: the exponential of an average *log* gives the **median**, not the mean. PYRA's predictions are therefore "typical-size" estimates, and the model card says so.

## The trap: R² measured in hectares

R² in hectares compares errors *squared, in hectares*. With this tail, a single 39 M ha fire contributes more squared error than thousands of normal fires combined, so **R² in hectares mostly measures whether the model guessed the few giants**. That's why PYRA reports:

| Metric | Role |
|---|---|
| `rmse_log` (error on the log scale) | **main metric**: used for tuning and selection |
| `within_factor_2` / `within_factor_10` | easy to explain: "25 % of predictions are within ×2 of the truth" |
| median absolute error in hectares | an error in hectares that the giants do not distort |
| `r2_ha`, `rmse_ha` | reported for completeness, never used to choose a model |

## Extremes: kept, not deleted

The R univariate analysis found many IQR "outliers" and **chose log1p over deleting them**. That was the right call, and the pipeline keeps it:
- the large fires are the most important events, so deleting them would make the model look better on paper while ignoring exactly the fires that matter;
- the clearly **impossible** values (212 % of Washington State) are documented in the provenance report and kept in the data. The final evaluation (step 6) reports results **with and without fires over 1 M ha**, so their influence is visible instead of hidden.
