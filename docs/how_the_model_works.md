# How the PYRA model works: inputs, computation, output

The question the model answers: **"If a fire starts here, on this date, how large is it likely to get?"**
It does *not* answer "will a fire start?".

## 1. The inputs: 6 values, all known before a fire

| Input | Type | Allowed values | Example (Attica, Greece) | Why it is used |
|---|---|---|---|---|
| `date` **or** `day_of_year` | date / integer 1–366 | any date | `2026-08-08` (= day 220) | Fire size depends on the season |
| `latitude` | number, −90 to 90 | trained range −43.0 to 70.1 | `38.0` | Location; also gives the hemisphere |
| `longitude` | number, −180 to 180 | trained range −131.6 to 153.8 | `23.7` | Location |
| `continent` | category | 7 values (`Africa`, `Asia`, `Europe`, `Europe/Asia`, `North America`, `Oceania`, `South America`) | `Europe` | Broad fire regime |
| `climate_zone` | category | 16 values (e.g. `Mediterranean`, `Boreal`, `Tropical`) | `Mediterranean` | Climate regime |
| `vegetation_type` | category | 31 values (e.g. `Maquis/Pine`, `Eucalyptus Forest`) | `Maquis/Pine` | Fuel type |

The full lists come from `GET /model/info` (field `input_schema`). An unknown value is refused with a 422 error that lists the allowed ones.

**What is NOT an input, and why:**
- **weather and drought**: when they are measured is undocumented, and they add no significant gain (step 6);
- **everything measured during or after the fire** (FRP, duration, severity, emissions, evacuations): leakage;
- **the anomaly-season flag**: known only in hindsight.

The reason for each excluded column is in `GET /model/info → excluded_columns`.

### The easy way: a region and a date

Each of the 42 regions has exactly one continent, climate zone and vegetation type. So you can send only:

```json
POST /predict/region
{ "region_id": "grc_att", "date": "2026-08-08" }
```

The API fills in the other inputs from the region's preset: typical latitude and longitude, and its landscape. `GET /regions` lists the 42 regions, with the months in which each has recorded fires.

### The full way: the six raw values

```json
POST /predict
{ "date": "2026-08-08", "latitude": 38.0, "longitude": 23.7,
  "continent": "Europe", "climate_zone": "Mediterranean", "vegetation_type": "Maquis/Pine" }
```

## 2. What happens inside: a worked example

The saved model is **one scikit-learn object**, so the API runs exactly the steps used in training:

```
6 raw inputs
  │ 1. feature engineering   day 220 → doy_sin, doy_cos ; latitude < 0 → is_southern_hemisphere
  │ 2. scaling / encoding    numbers standardised ; categories → 0/1 columns  (learned on 2001–2022)
  │ 3. Ridge regression      log-size = intercept + Σ coefficient × feature
  │ 4. back to hectares      area = exp(log-size) − 1
  ▼
estimate in hectares
```

**Step 1: engineering.** Day 220 becomes a point on a circle: `doy_sin = sin(2π·220/365) = −0.601` and `doy_cos = −0.799`. Latitude 38 is north, so `is_southern_hemisphere = 0`.

**Step 2: scaling.** Each number is expressed as *distances from the training average, in standard deviations*:

| Feature | Raw | Training mean | Std | Scaled |
|---|---:|---:|---:|---:|
| latitude | 38.0 | 16.6 | 29.7 | +0.720 |
| longitude | 23.7 | 6.6 | 86.6 | +0.198 |
| doy_sin | −0.601 | −0.352 | 0.610 | −0.409 |
| doy_cos | −0.799 | −0.316 | 0.636 | −0.759 |

The categories become 0/1 columns: `continent_Europe = 1`, `climate_zone_Mediterranean = 1`, `vegetation_type_Maquis/Pine = 1`, all others 0.

**Step 3: Ridge adds up the contributions** (on the log scale):

| Term | Contribution |
|---|---:|
| intercept (the reference fire: Africa, Arid/Mediterranean, Boreal Forest, at the average place and date) | 8.644 |
| latitude | −0.071 |
| longitude | −0.026 |
| doy_sin | +0.028 |
| doy_cos | +0.091 |
| continent = Europe | +0.125 |
| climate = Mediterranean | +0.085 |
| vegetation = Maquis/Pine | +0.225 |
| **Total (log-size)** | **9.100** (the rounded lines add up to 9.101) |

**Step 4: back to hectares.** `exp(9.100) − 1 ≈ 8,956 ha`.

A contribution on the log scale is a **multiplication** in hectares: +0.225 for Maquis/Pine means ×e^0.225 = ×1.25 compared with the reference vegetation.

## 3. What the model has learned (largest effects)

Multiplicative effect on the estimated size, compared with the reference category (Africa / Arid-Mediterranean / Boreal Forest), all else equal:

| Larger fires | Effect | Smaller fires | Effect |
|---|---:|---|---:|
| Eucalyptus Forest | ×2.46 | Grassland/Fynbos | ×0.62 |
| Oceania | ×1.96 | Savanna/Forest | ×0.67 |
| Conifer Forest | ×1.63 | Maquis/Cedar | ×0.80 |
| Asia | ×1.59 | Savanna | ×0.81 |
| Pine/Palmetto | ×1.57 | Shrubland | ×0.82 |
| Rainforest | ×1.50 | Tropical climate | ×0.82 |
| Southern Hemisphere | ×1.19 | | |

Read these together, not one by one. Continent, climate and vegetation are nested (the R `alias()` finding), so the effect of "Eucalyptus" partly stands in for "Australia". Ridge's penalty shares the effect between them instead of making it arbitrary.

The largest effects are **at most a factor of about 2.5**, while real fires in the same place vary by a factor of hundreds. That is why the model explains only about 5 % of the variation.

## 4. The answer you get back

Response to `POST /predict/region` with `{"region_id": "grc_att", "date": "2026-08-10"}`. It uses Attica's preset location, hence 8,961 rather than 8,956 ha:

```json
{
  "estimate_hectares": 8961.3,
  "range": { "low_hectares": 783.7, "high_hectares": 165675.6, "coverage": 0.8,
             "meaning": "80% of fires in the validation years ended up between these two values relative to their estimate." },
  "inputs_used": { "day_of_year": 222, "latitude": 37.7882, "longitude": 23.1096, "continent": "Europe", "...": "..." },
  "region": { "region_name": "Attica", "fire_months": [7, 8, 9], "...": "..." },
  "warnings": [],
  "model_version": "pyra_v1",
  "model_quality": "On unseen years 2023–2026 the model is slightly better than predicting one typical size for every fire (...); it explains 4.7% of the variance of log burned area.",
  "limitations": ["Does not predict whether a fire will start: the data contains only fires.", "..."]
}
```

| Field | Meaning |
|---|---|
| `estimate_hectares` | The **typical** size (a median-type value) for a fire starting there and then |
| `range` | **The honest part.** On years the model had not seen, 80 % of real fires fell between 0.09× and 18.5× their estimate: a factor of about 200 between the two bounds |
| `warnings` | Raised when you ask for something the model never saw: a location outside the training range, a month with no recorded fire in that region, or an unseen landscape combination |
| `model_quality` | The test result, written into the model card, so the dashboard can show it |

## 5. Try it

```bash
.venv/bin/uvicorn pyra.api.main:app --reload       # or: docker compose up -d
# open http://127.0.0.1:8000/docs : every endpoint can be tried from the browser

curl -s -X POST localhost:8000/predict/region -H 'Content-Type: application/json' \
     -d '{"region_id": "aus_nsw", "date": "2027-01-15"}'
```

Expect New South Wales in January to come out at about 24,700 ha (range 2,200 – 456,000) and Attica in August at about 9,000 ha. Ask for New South Wales in May and you get a warning: no fire has been recorded there in May.
