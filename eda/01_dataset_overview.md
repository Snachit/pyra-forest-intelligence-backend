# 1. Dataset overview

← [EDA index](README.md) · next: [2. The target](02_target_burned_area.md) →

## What one row is

**One row = one wildfire event that happened.** There are no rows for "a place and a day without a fire".

This single fact shapes the whole project:

- ✅ We can ask: *"Given that a fire starts here, at this time of year, how large might it get?"* That is **regression conditional on a fire**.
- ❌ We cannot ask: *"Will a fire start here?"* Answering that would need non-fire examples to compare with.

## Size and quality at a glance

| Property | Value | How it was checked |
|---|---:|---|
| Rows (events) | 9,277 | `len(df)` |
| Columns | 39 (1 target + 38 others) | `df.shape` |
| Missing values | **0** | `df.isna().sum()` (R: `colSums(is.na())`) |
| Duplicate rows | **0** | `df.duplicated()` |
| Duplicate `event_id` | **0** | `df.event_id.duplicated()` |
| Period | 2001 – 2026 (206 to 672 events per year) | `df.year` |
| Geography | 42 regions, 25 countries, 7 continent labels | `nunique()` |
| File fingerprint (SHA-256) | `c2daba4a…8222c` | checked by `pyra.data.validation` on every load |

A file with zero missing values and zero duplicates is unusual for real field data. Here it is **a first hint of generated data**, not proof of quality.

## The 39 columns, grouped by meaning

| Group | Columns | Known before ignition? |
|---|---|---|
| Identifier | `event_id` | not a feature |
| Time | `date`, `year`, `month`, `day_of_year`, `season` | ✅ yes (the date of the fire) |
| Place | `region_id`, `region_name`, `country`, `continent`, `latitude`, `longitude` | ✅ yes |
| Landscape | `climate_zone`, `vegetation_type` | ✅ yes |
| Weather | `air_temp_celsius`, `relative_humidity_pct`, `wind_speed_kmh`, `wind_direction` | ❓ undocumented: measured when? |
| Drought | `drought_index` | ❓ undocumented |
| Climate | `enso_phase`, `climate_anomaly_year` | ⚠️ ENSO is a fake sine wave; the anomaly flag is a hindsight label |
| **The fire itself** | `burn_area_hectares` (**target**), `burn_area_km2`, `fire_radiative_power_mw`, `severity`, `fire_duration_days`, `contained` | ❌ only during or after the fire |
| Cause | `human_caused` | ❌ known after an investigation |
| Detection | `detection_satellite`, `detection_confidence` | ❌ only once the fire is burning |
| Emissions | `co2_…`, `co_…`, `ch4_…`, `pm25_…`, `pm10_emissions_tonnes` | ❌ computed from the area burned |
| Consequences | `structures_threatened`, `structures_destroyed`, `evacuation_orders`, `people_evacuated` | ❌ after the fire |

The last column of this table is the most important result of the EDA. **Only the first four groups can be used for a pre-fire prediction.** Chapter 4 shows why the rest would be cheating.

## Data types

- 15 decimal, 11 integer, 12 text, 1 date column.
- The categories are clean: no spelling variants, no stray spaces. Continent labels: North America 2,287 · Africa 1,936 · Asia 1,489 · Europe 1,201 · Oceania 1,085 · South America 1,076 · Europe/Asia 203.
- `Europe/Asia` is a **label of its own** (used for the Anatolia coast), not an error, but it means `continent` is not a pure geographical category.

## Signs that the data is generated (details in `reports/dataset_provenance.md`)

| Observation | Why it is suspicious |
|---|---|
| Rows follow a strict loop: year → region | Real event logs are ordered by date or by ID |
| 300 events are dated after the file was last written (31 May 2026) | A file cannot contain fires that had not happened yet |
| `enso_phase` is an exact sine of the year | The real ENSO index (NOAA ONI) does not look like this |
| 2,651 detections by satellites not launched yet | e.g. NOAA-20 detections before November 2017 |
| One fire burned **212 % of Washington State** | Physically impossible |
| `severity` follows an exact threshold rule on 100 % of rows | Real severity labels are assessed by people |

**Conclusion:** the dataset is treated as a **synthetic teaching dataset of unverified origin**. The methods are real. Conclusions about real wildfires are not.
