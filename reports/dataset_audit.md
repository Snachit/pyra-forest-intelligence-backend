# PYRA: Dataset Audit for Pre-Fire Burned-Area Regression

**Date:** 2026-12-17
**Dataset:** `Data/wildfire_events.csv` (read-only; not modified)
**Scope:** inspection and audit only. No model has been trained. No feature has been removed from the data.

---

## 0. Summary

| Topic | Finding |
|---|---|
| Size | **9,277 rows × 39 columns**, 42 regions, 25 countries, 2001-01-07 → 2026-12-27 |
| Quality | 0 missing values, 0 duplicate rows, 0 duplicate `event_id`s |
| Target | `burn_area_hectares` is extremely right-skewed (skew 31.7). `log1p` makes it close to symmetric (skew 0.12) |
| Leakage | **Heavy.** `severity` is an exact rule on target + FRP (100 % reproducible). The 5 emission columns are the target times a per-ha factor (Spearman 0.96–0.98). The evacuation and structure columns are derived from `severity` |
| Hindsight label | `climate_anomaly_year` flags well-known catastrophic fire seasons (2003 Europe, 2009/2019 Australia, 2020 US, 2023 Canada…). It explains more of the target than any other non-leaky column (η² = 0.10) |
| Pre-fire signal | **Weak.** Weather (temperature, humidity, wind) has **zero** association with the target. `drought_index` is associated with the target *only through* anomaly years |
| Suspicious data | Season mislabelled in the Southern Hemisphere (1,775 events). 8 events dated in the future. Satellites used years before their launch. Coordinates scattered ±9° around region centres. Burned areas larger than the region itself. Implausible weather (e.g. Yakutia averaging 27.7 °C) |
| Likely nature | Many patterns point to a **synthetic or heavily simulated dataset** (see §4.8). This must be confirmed with the data provider before results are presented as real-world findings |
| Split | Primary: **temporal hold-out by year** (train ≤ 2020, validation 2021–2022, test 2023–2026), with expanding-window CV by year. Secondary: **leave-region-out** grouped CV. Never use random K-fold |

---

## 1. Project inspection

```
Project/
├── EDA/                                  # earlier EDA (Python notebook + Word explanation)
│   ├── EDA_PYRA.ipynb                    # analyses region × month AGGREGATE table, not event data
│   ├── Data/regional_seasonality.csv     # 143 rows = 42 regions × fire-season months
│   ├── Data/Dataset infos.md             # column dictionary (has inaccuracies, see below)
│   └── figures/*.png
├── PYRA — Forest Intelligence/           # Next.js dashboard (separate, not touched)
└── PYRA — Forest Intelligence Backend/   # this backend
    ├── .venv/                            # Python env (pandas 3.1, scikit-learn 1.10, xgboost 3.4, fastapi)
    ├── requirements.txt
    ├── Data/wildfire_events.csv          # ← the event-level dataset
    └── reports/dataset_audit.md          # this file
```

**Observations**

1. **Path mismatch.** The brief says the dataset is at `../Data/wildfire_events.csv` relative to the backend. It is actually at **`./Data/wildfire_events.csv`** inside the backend directory. `../Data` does not exist. The training pipeline should read the path from config rather than hard-coding it.
2. The backend has no Python source yet: no FastAPI app and no ML code. Only the environment and the data exist.
3. The previous EDA notebook (`EDA/EDA_PYRA.ipynb`) analysed `regional_seasonality.csv`, a **region × month aggregate**. Its `events` column sums to 9,277, which matches this file. Its conclusions about drought and FRP were drawn from aggregated means and **do not carry over to event level** (see §5.4).
4. `Dataset infos.md` differs from the real file:
   - It lists 38 features. The file has **39 columns**; `longitude` is missing from the doc.
   - The typos it warns about (`air_temp_celisius`, `severty`, `humain_caused`, `fire_duration`, `pm25_emission_tonnes`…) **do not exist in the CSV**. The real names are spelled correctly, so no renaming is needed.
   - It reports 9,278 records. The CSV has 9,278 lines including the header, which is **9,277 records**.

---

## 2. Column inventory

All columns are fully populated (**0 missing values anywhere**).

| # | Column | Dtype | Unique | Range / levels |
|---|---|---|---:|---|
| 1 | `event_id` | str | 9,277 | `WF0000001`…; unique key |
| 2 | `date` | str (ISO date) | 4,605 | 2001-01-07 → 2026-12-27 |
| 3 | `year` | int | 26 | 2001–2026 |
| 4 | `month` | int | 12 | 1–12 (median 8) |
| 5 | `day_of_year` | int | 334 | 1–362 |
| 6 | `season` | str | 4 | Summer 4,340 · Autumn 2,970 · Winter 1,029 · Spring 938 |
| 7 | `region_id` | str | 42 | 167–299 events per region |
| 8 | `region_name` | str | 42 | 1:1 with `region_id` |
| 9 | `country` | str | 25 | USA 1,666 · Australia 1,085 · Brazil 654 … |
| 10 | `continent` | str | 7 | includes `Europe/Asia` (Turkey) |
| 11 | `latitude` | float | 9,208 | −42.98 → 70.07 |
| 12 | `longitude` | float | 9,244 | −131.60 → 153.77 |
| 13 | `climate_zone` | str | 16 | Tropical 2,461 · Mediterranean 2,135 … |
| 14 | `vegetation_type` | str | 31 | Savanna 634 · Boreal Forest 621 … |
| 15 | `fire_radiative_power_mw` | float | 7,112 | 10 → 99,831 (median 474) |
| 16 | **`burn_area_hectares`** | float | 9,060 | **3.9 → 39,125,447 (median 7,790)** |
| 17 | `burn_area_km2` | float | 7,721 | = hectares / 100 (max abs diff 0.005) |
| 18 | `severity` | str | 4 | Moderate 3,360 · High 2,648 · Extreme 2,332 · Low 937 |
| 19 | `fire_duration_days` | int | 104 | 1 → 120 (median 4; 2,397 events = 1 day) |
| 20 | `contained` | int (0/1) | 2 | 75.4 % = 1 |
| 21 | `human_caused` | int (0/1) | 2 | 56.4 % = 1 |
| 22 | `detection_satellite` | str | 6 | VIIRS S-NPP, VIIRS NOAA-20, MODIS Terra/Aqua, Sentinel-3, Landsat 8/9 |
| 23 | `detection_confidence` | str | 3 | High 6,013 · Nominal 2,613 · Low 651 |
| 24–28 | `co2/pm25/pm10/co/ch4_emissions_tonnes` | float | 8,076–8,687 | all strictly positive, heavy-tailed |
| 29 | `air_temp_celsius` | float | 251 | 20.0 → 45.0 |
| 30 | `relative_humidity_pct` | float | 301 | 5.0 → 35.0 |
| 31 | `wind_speed_kmh` | float | 551 | 5.0 → 60.0 |
| 32 | `wind_direction` | str | 8 | N, NE, E, SE, S, SW, W, NW (~uniform) |
| 33 | `drought_index` | float | 761 | 0.203 → 1.000 (821 events exactly 1.000) |
| 34 | `structures_threatened` | int | 241 | 0 → 1,560 (median 0) |
| 35 | `structures_destroyed` | int | 104 | 0 → 460 (median 0) |
| 36 | `evacuation_orders` | int (0/1) | 2 | 27.1 % = 1 (despite the plural name, this is a binary flag) |
| 37 | `people_evacuated` | int | 1,524 | 0 → 430,858 |
| 38 | `enso_phase` | float | 19 | −0.997 → 0.997 |
| 39 | `climate_anomaly_year` | int (0/1) | 2 | 12.4 % = 1 |

Dtype notes: `date` is loaded as a string and needs parsing. Several 0/1 flags are stored as `int` and should be treated as binary or categorical.

---

## 3. Data quality

### 3.1 Missing values and duplicates
- **Missing values:** none in any column.
- **Exact duplicate rows:** 0. **Duplicate `event_id`:** 0. **Duplicates ignoring `event_id`:** 0.
- **Same region and same date:** 997 events fall in 483 `(region_id, date)` groups of two or more (514 rows beyond the first of each group), but every one has different coordinates. They are **not** duplicates. They could be separate detections belonging to one fire complex, but nothing in the data identifies fire complexes, so this cannot be verified. No action was taken.

### 3.2 Internal consistency checks (passed)
- `date` agrees with `year`, `month` and `day_of_year` on every row (0 mismatches).
- `region_id` → `region_name`, `country`, `continent`, `climate_zone`, `vegetation_type` is **strictly 1:1** (each region has exactly one value of each).
- `structures_destroyed ≤ structures_threatened` on every row.
- `evacuation_orders = 0` ⇒ `people_evacuated = 0` on every row. 4 events have an order but 0 evacuees.
- Every region appears in **all 26 years**, but only in **3–6 specific fire-season months** (e.g. Siberia Jun–Aug, India Mar–May, NSW Nov–Feb).

### 3.3 Suspicious values (flagged, **not** modified)

| # | Issue | Evidence | Impact |
|---|---|---|---|
| S1 | **`season` wrong in the Southern Hemisphere** | For events with latitude < 0, March is labelled *Spring* (69 events) and Sep/Oct/Nov are labelled *Autumn* (1,706 events). Southern-Hemisphere March is autumn and Sep–Nov is spring. Dec–Feb = Summer and Jul–Aug = Winter are correct. **1,775 events** are mislabelled | `season` is unreliable as stored |
| S2 | **`season` depends on the sign of the event's latitude, not on the region** | 6 regions that cross the equator (`bra_am`, `bra_pa`, `col_meta`, `idn_kal`, `idn_sum`, `tza_tab`) give **opposite seasons to events in the same month** (541 events). Seasons are also of little meaning in the tropics | More noise in `season` |
| S3 | **Future-dated events** | 8 events are dated 2026-12-22 → 2026-12-27, after the audit date (2026-12-17): `aus_wa` ×4, `eth_rift`, `rsa_kzn`, `nam_osh` ×2 | Cannot be real observations. 2026 as a whole is incomplete or projected |
| S4 | **Physically impossible burned areas** | Max 39.1 M ha in `us_wa` (2025-07-27). Washington State's whole area is about 18.5 M ha. 36.9 M ha in `aus_nsw`, 11.7 M ha in `us_fl`. 102 events exceed 1 M ha and 11 exceed 10 M ha | The extreme tail is not physically credible. Kept, but flagged |
| S5 | **Coordinates scattered around region centres** | Each region's points cover about 15° × 15° (offset from the centroid ≈ ±9°, bell-shaped). For example, "Attica" (≈ 3,800 km² around Athens) spans 30–44 °N / 16–29 °E, which reaches North Africa and the open sea | Within a region, latitude and longitude carry no information |
| S6 | **Satellites used before their launch** | VIIRS NOAA-20 (launched Nov 2017): 1,166 events dated before launch. VIIRS S-NPP (Oct 2011): 938. Sentinel-3 (Feb 2016): 361. Landsat 8 (Feb 2013): 142. MODIS Aqua (May 2002): 44 | `detection_satellite` looks randomly assigned |
| S7 | **Implausible weather** | Temperature is bounded 20–45 °C; humidity and wind are almost perfectly uniform (5–35 %, 5–60 km/h). Humidity and wind are unrelated to region or month (η² ≤ 0.007). Temperature varies somewhat by region (η² = 0.16; regional means 27.0–35.3 °C) but not by month (η² = 0.02): Yakutia averages 27.7 °C, and January in the Northern Hemisphere averages 29.9 °C. *(Corrected 2026-12-17 after the provenance investigation; the first version said temperature was unrelated to region.)* | Weather columns look like random draws |
| S8 | **`drought_index` capped at 1.0** | 821 events are exactly 1.000, **all in `climate_anomaly_year = 1`** region-years. Outside anomaly years the maximum is 0.949 | Values were capped, and the column is tied to the anomaly flag |
| S9 | **`enso_phase` is a sine wave of the year** | One value per year, 19 distinct values, following sin(≈1.65·(year − 2001)). It **does not match the historical ONI record** under either sign convention: 2015 (strong El Niño) = −0.916, 2023 (El Niño) = −0.969, 2010 (La Niña) = +0.736, 2011 (La Niña) = −0.736 | Not a real ENSO index. It is a function of `year` |
| S10 | **Duration unrelated to area** | Spearman(duration, log area) = 0.002 overall and ≈ 0 within every severity level. A 1-day fire burns 13.5 M ha (`us_co`, 2020-09-13). 23 events sit exactly at the 120-day cap | Physically implausible |
| S11 | **`contained` and `human_caused` unrelated to anything** | Mean log area is identical across their levels (9.025 vs 9.020, 9.003 vs 9.035) | They look like random flags |

---

## 4. Target variable: `burn_area_hectares`

### 4.1 Distribution

| Statistic | Raw (ha) | `log1p(ha)` |
|---|---:|---:|
| Mean | 91,184 | 9.02 |
| Std | 827,561 | 2.07 |
| Median | 7,790 | 8.96 |
| Skewness | **31.7** | **0.12** |
| Kurtosis | 1,255 | ≈ normal |

Quantiles (ha): 1 % = 74 · 10 % = 595 · 25 % = 2,033 · 50 % = 7,790 · 75 % = 32,796 · 90 % = 120,004 · 99 % = 1.14 M · 99.9 % = 10.7 M · max = 39.1 M.

**The top 1 % of events (92 fires) account for 52 % of all burned area.**

### 4.2 Implications
- **Model `log1p(burn_area_hectares)`.** On the log scale the target is nearly Gaussian. Predictions are converted back with `expm1`. Converting a mean-log prediction back gives the median, not the mean; a smearing correction is needed if mean hectares are required.
- **Evaluation metrics:** RMSE and MAE on the log scale, plus median absolute error in hectares and error by size class. Raw-scale RMSE is dominated by about 10 extreme rows, so it is a poor metric here.
- **Outliers:** keep them, as the earlier EDA decided, but report metrics with and without the physically impossible tail (S4).
- `burn_area_km2` is the same quantity as the target (ha / 100). **It must never be a feature.**

### 4.3 How much of the target is explainable before a fire? (descriptive only, not a model)

Share of variance in log area explained by group means (η², in-sample):

| Grouping | η² |
|---|---:|
| `severity` *(leakage)* | 0.740 |
| `evacuation_orders` *(leakage)* | 0.457 |
| `region_id × year` | 0.227 |
| `region_id × climate_anomaly_year` | 0.135 |
| `climate_anomaly_year` | 0.102 |
| `region_id` | 0.055 |
| `vegetation_type` | 0.051 |
| `climate_zone` | 0.037 |
| `month` | 0.007 |
| `season` | 0.005 |
| `detection_*`, `wind_direction`, `contained`, `human_caused` | 0.000 |

Spearman correlation with log area: emissions 0.96–0.98 · `evacuation_orders` 0.68 · FRP 0.66 · `structures_threatened` 0.55 · `climate_anomaly_year` 0.30 · `drought_index` 0.17 · **temperature 0.007 · humidity −0.001 · wind −0.004 · duration 0.002**.

**Takeaway:** once the leaky columns are removed, the explainable signal is small: mostly *which region* and *whether it was an exceptional year*. An honest pre-fire model should expect a **log-scale R² of roughly 0.05–0.15**. The remaining spread is wide: a residual SD of about 1.96 log units means a typical error of about ×7. This should drive the product design: predicting **ranges or size classes with uncertainty** is more honest than giving a single number of hectares.

### 4.4 `climate_anomaly_year` and `drought_index` (important)

- `climate_anomaly_year` has a **single value per region-year**. 48 of 1,092 region-years are flagged, and they match well-known disaster seasons: 2003 SW Europe heatwave, 2009 and 2019 Australia, 2015 Indonesia, 2020 US West, 2021 Mediterranean and Siberia, 2023 Canada, 2024 Amazon. 2025 is flagged for all of Australia and the US. **2026 has no flagged region-year.** That fits a label assigned in hindsight once a season's outcome is known.
- In anomaly region-years: about 3× more events per region-year (24.0 vs 7.8), and the median burned area is **7.1× larger**.
- `drought_index` averages 0.93 in anomaly region-years and 0.53 otherwise, and every value of 1.000 falls in an anomaly year.
- **Outside anomaly years, drought has no association with burned area** (Spearman 0.006; mean within-region Spearman −0.000). Inside anomaly years it is also near zero (0.064).
  ⇒ **The drought signal comes entirely from its link to the anomaly flag.** If `drought_index` is a real pre-ignition measurement, it is a legitimate early warning that a season may be exceptional. If it was computed over the fire season, it is leakage.

### 4.5 Distribution shift over time
The share of anomaly events is 8.1 % in 2001–2020, 16.7 % in 2021–2022 and **25.4 % in 2023–2026**. A temporal test set will therefore contain far more extreme fires than the training years. Metrics must be reported separately for anomaly and non-anomaly events.

---

## 5. Feature classification

Legend: ✅ usable before a fire · ⚠️ availability must be verified · ⛔ post-event / leakage · ➖ redundant or unsuitable

### 5.1 Identifiers and time

| Feature | Class | Reasoning |
|---|---|---|
| `event_id` | ➖ | Identifier only. |
| `date` | ✅ (for derivation and splitting) | The planned date is known in advance. Use it to derive cyclical time features and to define temporal splits; do not use it as a raw feature. It is undocumented whether `date` is the ignition, detection or report date (**to verify**). |
| `year` | ➖ (as a feature) | Known in advance, but tree models cannot extrapolate to future years, and its weak correlation with the target (0.063) comes from anomaly years clustering after 2019. Use it for splitting, not as an input. |
| `month` | ✅ / ➖ | Known in advance. Exactly determined by `day_of_year` (no day maps to two months). Keep **one** of the two (see §6). |
| `day_of_year` | ✅ | Known in advance. Finest time resolution. Encode cyclically (sin/cos). |
| `season` | ➖ | Redundant (`season` = f(month, hemisphere)) **and wrong** for 1,775 Southern-Hemisphere events (S1, S2). Do not use as stored. If wanted, recompute it from month + hemisphere. |

### 5.2 Location and landscape

| Feature | Class | Reasoning |
|---|---|---|
| `region_id` | ✅ (temporal split only) | Known in advance. Useful when the region was seen in training, but cannot generalise to new regions. |
| `region_name` | ➖ | 1:1 with `region_id`. |
| `country` | ➖ | Determined by region. Adds only a coarser grouping. |
| `continent` | ✅ | Determined by region. A coarse level that generalises to unseen regions. |
| `latitude`, `longitude` | ✅ (with caveat) | The location of interest is a natural API input. In this data they are scattered around the region centre (S5) and carry **no within-region signal** (within-region Spearman ≈ −0.004). |
| `climate_zone` | ✅ | Static, known in advance. Determined by region (Tropical spans 12 regions). Generalises to unseen regions. |
| `vegetation_type` | ✅ | Static fuel proxy. Determined by region (at most 3 regions share a value). |

### 5.3 Fire characteristics, detection and outcomes

| Feature | Class | Reasoning |
|---|---|---|
| `burn_area_km2` | ⛔ | **Target duplicate** (ha / 100). |
| `severity` | ⛔ | **Exactly derived from the target.** `severity = max(class(area; 1k/10k/50k ha), class(FRP; 200/800/2,000 MW))` with levels Low/Moderate/High/Extreme reproduces the label on **100.00 %** of rows. Using it would leak the answer. |
| `fire_radiative_power_mw` | ⛔ | Satellite measurement of an **active** fire, so it only exists after ignition and detection. Strongly associated with the target (Spearman 0.66) and used to build `severity`. It could only be considered for a separate "after first detection" model, and only if it is the *first* overpass value; it is probably a peak or aggregate value. |
| `fire_duration_days` | ⛔ | Only known after the fire ends. (It also has no association with area, S10.) |
| `contained` | ⛔ | Outcome of firefighting, known only after the fire. No signal either (S11). |
| `human_caused` | ⛔ | The cause comes from **post-fire investigation**, and it cannot be known before a fire starts. No signal (η² = 0.000). Could only be a scenario input ("if ignited by humans…"), which this data gives no reason to support. |
| `detection_satellite` | ⛔ / ➖ | Exists only after detection. Anachronistic values (S6). No signal. |
| `detection_confidence` | ⛔ / ➖ | Exists only after detection. No signal. |
| `co2/pm25/pm10/co/ch4_emissions_tonnes` | ⛔ | **Computed from burned area**: CO₂ ≈ 0.32 t/ha × area (CV ≈ 17 % within each vegetation type), PM10/PM2.5 ≈ 2.0 (range 1.5–2.5). Spearman with target 0.96–0.98. **Direct target leakage.** |
| `structures_threatened` | ⛔ | Assessed during the fire. Always 0 for Low/Moderate severity, so it follows from `severity`. |
| `structures_destroyed` | ⛔ | Post-event damage. Always 0 for Low/Moderate. |
| `evacuation_orders` | ⛔ | Issued during the fire. **100 % of Extreme fires** have one, 6.8 % of High, 0 % of Low/Moderate, so it is a function of `severity`. |
| `people_evacuated` | ⛔ | Post-event count. 0 whenever there is no order. |

### 5.4 Weather and climate

| Feature | Class | Reasoning |
|---|---|---|
| `air_temp_celsius` | ⚠️ | Undocumented whether this is pre-ignition, the ignition-day value, the value during the fire, or a fire-period average. In this data it has **no association** with the target (ρ = 0.007) or month, and only a moderate region effect (S7). If it is from the fire period, it is leakage in principle. If pre-ignition or forecast, it is usable. **Do not assume either way.** |
| `relative_humidity_pct` | ⚠️ | Same timing question. Uniform 5–35 %. No signal (ρ = −0.001). |
| `wind_speed_kmh` | ⚠️ | Same. Uniform 5–60 km/h. No signal (ρ = −0.004). |
| `wind_direction` | ⚠️ | Same. Uniform over 8 directions. No signal (η² = 0.000). If kept, encode as sin/cos of the angle. |
| `drought_index` | ⚠️ (high priority) | Drought indices (KBDI, SPEI, etc.) are normally available before ignition, which makes this the most plausible pre-fire weather and climate feature. **But** the scale, source and measurement time are undocumented; it is capped at 1.0; and its whole association with the target comes through `climate_anomaly_year` (§4.4). Usable **if** confirmed to be measured before ignition. |
| `enso_phase` | ⚠️ / ➖ | Real ENSO indices are published monthly and forecast months ahead, so in principle they are usable. **This column is a sine wave of `year`** that does not match the historical record (S9). It is therefore equivalent to a `year` encoding and has no signal (ρ = −0.013). Replace it with real NOAA ONI values lagged ≥ 1 month, or exclude it. |
| `climate_anomaly_year` | ⛔ (hindsight label) | One flag per region-year that matches famous catastrophic seasons, with none in 2026 (§4.4). A calendar-year flag also covers months *before* the disaster (e.g. Jan–Feb 2019 is flagged for the Black Summer that started in Sep 2019). It is not something a forecaster would know at the start of a season. **Exclude from the main model.** It could be used in a separate *scenario* mode ("assume an exceptional season") clearly labelled as such, but not to report predictive accuracy. |

### 5.5 Summary by class

| Class | Features |
|---|---|
| ✅ Potentially usable before a fire | `date` (derived features), `day_of_year` / `month`, `region_id`, `continent`, `climate_zone`, `vegetation_type`, `latitude`, `longitude` |
| ⚠️ Requires verification of availability | `drought_index`, `air_temp_celsius`, `relative_humidity_pct`, `wind_speed_kmh`, `wind_direction`, `enso_phase` |
| ⛔ Post-event information / leakage | `burn_area_km2`, `severity`, `fire_radiative_power_mw`, `fire_duration_days`, `contained`, `human_caused`, `detection_satellite`, `detection_confidence`, all 5 `*_emissions_tonnes`, `structures_threatened`, `structures_destroyed`, `evacuation_orders`, `people_evacuated`, `climate_anomaly_year` |
| ➖ Redundant or unsuitable | `event_id`, `region_name`, `country`, `season`, `year` (as a feature), and one of `month` / `day_of_year` |

---

## 6. `month`, `day_of_year` and `season`: redundancy

- **`month` is fully determined by `day_of_year`** in this data (each day maps to exactly one month). Both are derived from `date`.
- **`season` is a deterministic function of `month` and the sign of the event's latitude**, and it is mislabelled for 1,775 Southern-Hemisphere events and inconsistent for 541 events in equator-crossing regions.
- None of them is useful on its own: η²(month) = 0.007, η²(season) = 0.005. Fire seasons are **region-specific** (each region only appears in 3–6 months), so time of year matters only together with location.
- **Recommendation:** derive one cyclical pair from `date` (`doy_sin`, `doy_cos`, or `month_sin`, `month_cos`) plus a `hemisphere` flag. Drop `season` as stored; recompute it correctly only if needed for display or reporting. Tree models can then learn the region × time interactions.

---

## 7. Train/test splitting strategy

### 7.1 Data structure to respect
- **Every region appears in every year** (42 × 26 = 1,092 region-years, 1–51 events each, median 7).
- **Events within a region-year are correlated.** Region-year means explain η² = 0.227 of the target, versus 0.135 for region × anomaly flag. Those region-years share an anomaly status, a drought regime and other shared conditions.
- **The target distribution shifts over time** (anomaly share 8 % → 25 %; §4.5).

### 7.2 Recommendation

**Primary: temporal hold-out by year.** This matches the real use case: predicting future seasons from past ones.

| Split | Years | Events | Anomaly share |
|---|---|---:|---:|
| Train | 2001–2020 | 6,476 | 8.1 % |
| Validation | 2021–2022 | 953 | 16.7 % |
| Test (touched once) | 2023–2026 | 1,848 | 25.4 % |

- Tune hyperparameters with **expanding-window CV by year** inside train and validation, e.g. train ≤ *Y* − 1 and validate on *Y* for *Y* = 2016 … 2022. Whole years always stay on one side, so no region-year is ever split.
- Fit every preprocessing step (encoders, imputers, target encoding) **on the training fold only**, inside a scikit-learn `Pipeline`.
- Report test metrics **overall and split by anomaly/non-anomaly** (the anomaly flag is used for evaluation only, never as an input).
- **Decision needed on 2026:** it contains 8 future-dated events (S3) and looks incomplete or projected. Options: (a) keep it in test as is, (b) drop the 8 future-dated rows from evaluation only, (c) move all of 2026 to a separate "projection" set. My suggestion is **(b)**, applied in the pipeline and never by editing the CSV.

**Secondary: leave-region-out grouped CV** (`GroupKFold` with `region_id` as the group, e.g. 6 folds of 7 regions, balanced by continent where possible). This measures how well the model generalises to a **region it has never seen**. In this setup `region_id` (and `country`) **cannot** be features; only transferable attributes (`continent`, `climate_zone`, `vegetation_type`, lat/lon, time, drought) can. Note that `vegetation_type` and `climate_zone` are almost unique per region, so their value for new regions is limited.

**Do not use random K-fold or a random train/test split.** Events from the same region-year would appear in both sets and share an unobserved region-year effect, which inflates scores. Leaky columns would make this far worse.

**Baselines to beat:** (1) the global median of log area; (2) the per-region median of log area from training years. Any model that does not clearly beat baseline (2) adds no value.

---

## 8. Limitations of this dataset

1. **Only fires are recorded. There are no non-fire observations.** Every row is a fire that happened and was detected. The model therefore estimates **E[log burned area | a fire occurs at this place and time]**, the *expected size given ignition*. It **cannot** estimate the probability that a fire occurs, and it must not be presented as a fire-risk or ignition-probability model. A combined risk score (P(fire) × expected size) would need negative samples, e.g. location-days without fire from a gridded product such as NASA FIRMS, which are not in this dataset.
2. **Fire-season months only.** Each region appears in 3–6 months. Predictions for other region-months (e.g. Siberia in January) are extrapolation and should be refused or flagged by the API.
3. **Only 42 regions.** Predictions for locations outside them are unsupported, beyond what leave-region-out CV can show.
4. **Selection by detection.** Small fires below the satellite detection threshold are probably missing (min 3.9 ha), which biases the size distribution upward.
5. **Key pre-fire drivers are absent**: fuel load and moisture, topography, distance to roads or settlements, population density, firefighting capacity, and lagged multi-week weather. Their absence largely explains the low expected R².
6. **Undocumented timing.** The measurement time of every weather and climate column is unknown, so their eligibility as pre-fire inputs cannot be confirmed from the data alone.
7. **Likely synthetic or simulated data** (§3.3: S4–S11, plus the exact severity rule and the near-deterministic emissions). Conclusions about real-world drivers, such as "temperature does not matter", **must not** be drawn from this data. Performance here says little about performance on real fires.

---

## 9. Proposed feature set (for approval)

### Set A: core pre-fire features (recommended baseline)

| Feature (engineered from) | Type | Notes |
|---|---|---|
| `doy_sin`, `doy_cos` (from `date`) | numeric | replaces `month`, `day_of_year`, `season` |
| `hemisphere` (from `latitude` sign, or from region centroid) | binary | so the model can learn season by hemisphere |
| `latitude`, `longitude` | numeric | location of interest, the natural API input |
| `continent` | categorical | generalises to unseen regions |
| `climate_zone` | categorical | static landscape descriptor |
| `vegetation_type` | categorical | static fuel proxy |
| `drought_index` | numeric | **included only if you confirm it is measured before ignition** |

Target: `log1p(burn_area_hectares)`, converted back with `expm1` (with smearing correction if mean hectares are needed).

### Set B: ablations (evaluated separately, only if availability is confirmed)
- **B1, region identity:** add `region_id` (temporal split only).
- **B2, weather:** `air_temp_celsius`, `relative_humidity_pct`, `wind_speed_kmh`, `wind_direction` (sin/cos), **only if confirmed to be pre-ignition or forecast values**. Expected gain: about zero in this data.
- **B3, ENSO:** only if replaced with real NOAA ONI values lagged ≥ 1 month. The current `enso_phase` should not be used.

### Explicitly excluded (kept in the CSV, never used as model inputs)
`burn_area_km2`, `severity`, `fire_radiative_power_mw`, `fire_duration_days`, `contained`, `human_caused`, `detection_satellite`, `detection_confidence`, `co2/pm25/pm10/co/ch4_emissions_tonnes`, `structures_threatened`, `structures_destroyed`, `evacuation_orders`, `people_evacuated`, `climate_anomaly_year` (evaluation stratification only), `event_id`, `region_name`, `country`, `season`, `year`, raw `month`, raw `day_of_year`.

### Open questions for the project owner
1. Is the dataset real, simulated, or a mix? What are the sources of the weather and drought columns?
2. **When** are `air_temp_celsius`, `relative_humidity_pct`, `wind_speed_kmh`, `wind_direction` and `drought_index` measured relative to ignition?
3. How is `climate_anomaly_year` defined, and by whom, and when?
4. Does `date` mean the ignition, detection or report date?
5. How should 2026 and the 8 future-dated events be handled (§7.2)?
6. Should the physically impossible extreme areas (S4) be excluded from evaluation, or kept as is?

---

## Appendix: method
All figures were computed with pandas on the unmodified CSV, using the project `.venv` (pandas 3.1.2, scikit-learn 1.10). Associations use Spearman rank correlation (robust to skew) and η² from group means of `log1p(burn_area_hectares)`. To check whether `severity` is determined by other columns, a shallow decision tree predicting `severity` was used as a diagnostic only (area + FRP gave 100 % CV accuracy). The closed-form threshold rule in §5.3 was then confirmed exactly (100.00 % match). No model of `burn_area_hectares` was fitted. Satellite launch dates: Terra 1999-12-18, Aqua 2002-05-04, S-NPP 2011-10-28, Sentinel-3A 2016-02-16, Landsat 8 2013-02-11, NOAA-20 2017-11-18.
