# PYRA: Workmap to the Defence (21 Dec 2026) and Beyond

**Written:** 19 Dec 2026 · **Time left:** about 2 working days
**Goal:** a scientifically honest, working, explainable ML system that you understand well enough to defend, and that also works as a portfolio project.

---

## 0. The one-sentence story of PYRA

> *"I set out to predict wildfire burned area before ignition. My audit showed that most strong-looking features leak the answer and that the dataset is very likely synthetic. So I built a leakage-free, time-validated pipeline and API, and I can show exactly how much a dishonest pipeline would have over-claimed."*

The jury will remember this story. Every slide, file and demo below supports it.

---

## 1. Where the project stands (verified)

| Area | Status | Evidence |
|---|---|---|
| Dataset audit | ✅ done | `reports/dataset_audit.md` |
| Provenance investigation | ✅ done | `reports/dataset_provenance.md`, `investigations/provenance_checks.py` |
| EDA (Python, aggregated file) | ✅ done | `../EDA/EDA_PYRA.ipynb`, figures |
| EDA in R (uni/bi/multivariate, VIF, `alias()`) | ✅ found (19 Dec) | `../EDA/univariate analysis/` (5 scripts + Rmd report), `../EDA/Bivariate analysis/` (script + Rmd EN/FR reports). ⚠️ **`Multivariate analysis/` has no saved script**: its code exists only in `.Rhistory` / `.RData`. Save it as `03_multivariate_analysis.R` before the defence. |
| ML pipeline | ❌ not started | No `src/` code yet |
| FastAPI | ❌ not started | — |
| Dashboard | 🟡 static Next.js UI | `PredictionForm` uses a demo hook (`use-prediction-demo.ts`) that only sets `hasRun = true` and has no backend call |
| Version control | ⚠️ **backend is not a git repo** | Do this first (Step 1): it protects your work and it is your portfolio. |

### Small corrections to the specification document
- §3 says *"Summer and Winter are swapped by a faulty rule"*. More precisely, **only** Summer and Winter were swapped for the Southern Hemisphere, and Spring/Autumn were **not**. That is why the March and Sep–Nov labels are wrong.
- §6.4 says *"metrics should be calculated after converting predictions back to hectares"*. With skew 31.7, R² and RMSE in hectares are dominated by about 10 giant fires and will probably be close to 0 or negative for **every** model. Recommendation: make **log-scale RMSE/MAE/R² the primary metrics**, and report **median absolute error in hectares** plus hectare-scale MAE/RMSE as secondary metrics. Explain why in one slide; it is a strong point if the jury raises it.
- §8's proposed folder tree (`dashboard/` + `backend/` under one root) differs from the real layout (two sibling folders). **Do not restructure before the defence.** The risk is high and the benefit is zero.

---

## 2. Decisions to lock today (Step 0)

These are my proposed defaults. Approving them unblocks all the code.

| # | Decision | Proposed default | Why |
|---|---|---|---|
| D1 | Dataset framing | **Synthetic teaching dataset of unverified provenance** | Evidence in the provenance report; honest and defensible |
| D2 | Leakage exclusions | As in spec §5.1, plus `human_caused` | Not available before ignition / derived from target |
| D3 | Core features | `doy_sin`, `doy_cos`, `hemisphere`, `latitude`, `longitude`, `continent`, `climate_zone`, `vegetation_type` | Plausibly known before ignition |
| D4 | Weather + `drought_index` | **Excluded from main model**; tested **only** in a clearly labelled ablation ("assumes pre-ignition") | Timing unverifiable |
| D5 | `region_id` | Ablation only | Spec §5.3 |
| D6 | Future-dated records | **Exclude the 8 events dated after 18 Dec 2026** from all splits; document the rule in config | Minimal, explicit, reproducible |
| D7 | Impossible areas | **Keep in training** (the log target limits their influence); report test metrics **with and without events > 1 M ha** as a sensitivity check | Don't delete silently; show the impact |
| D8 | Split | Train 2001–2020 · Validation 2021–2022 · Test 2023–2026 (after D6) | Chronological, matches the use case |
| D9 | Target | `log1p(burn_area_hectares)`; back-transform with `expm1`, which gives the **median** in hectares | Skew 31.7 → 0.12 |
| D10 | Primary metric | Log-scale RMSE (model selection on validation); secondary: MAE/R² log, median AE ha, MAE/RMSE ha | See §1 correction |

---

## 3. The two-day plan

Each step lists **what you build**, **what you must understand**, and **the proof it's done**. Every step ends with a git commit.

### Day 1: Friday 19 Dec, the ML core (most important day)

| Step | Build | Understand (be able to say it out loud) | Done when |
|---|---|---|---|
| **1. Repo hygiene** (30 min) | `git init` the backend; `.gitignore` (`.venv/`, `models/*.joblib`, `__pycache__`); `README.md` skeleton; `requirements.txt` cleaned to direct dependencies only | Why version control is part of reproducibility | First commit pushed to a private GitHub repo |
| **2. Config + data layer** (1 h) | `src/pyra/config.py` (paths anchored on `__file__`, `PYRA_DATA_PATH` override, cut-off date, feature lists, split years, random seed) · `src/pyra/data/loader.py` · `src/pyra/data/validation.py` (expected columns, dtypes, ranges, CSV SHA-256) | Why config is separate from logic; why paths must not depend on the working directory | `python -m pyra.data.loader` prints shape + hash from any folder |
| **3. Features** (1.5 h) | `src/pyra/features/engineering.py`: day-of-year sin/cos, hemisphere, apply D6 filter · sklearn `ColumnTransformer` (one-hot for categoricals, scaling for numerics in the linear model) | Why cyclic encoding; why the transformer is **fit on train only** (it lives inside the `Pipeline`) | Unit test: `doy=1` and `doy=365` give nearly the same (sin, cos) |
| **4. Split + baselines** (1 h) | `src/pyra/training/split.py` (year-based) · baselines: global median, per-region median | "Any model must beat the per-region median, or it adds nothing" | Baseline scores on validation printed |
| **5. Models** (2 h) | `src/pyra/training/train.py`: Linear Regression, Random Forest, XGBoost, each as **one `Pipeline(preprocess → model)`** wrapped in `TransformedTargetRegressor(func=log1p, inverse_func=expm1)` · light tuning with **expanding-window CV by year** · save best pipeline with `joblib` + `model_card.json` (features, metrics, data hash, date, versions) | Train/serve skew and why saving the *whole pipeline* prevents it; bias-variance; why trees capture region × season interactions | `models/pyra_v1.joblib` + `models/model_card.json` exist |
| **6. Evaluation** (1.5 h) | `src/pyra/evaluation/`: metrics (D10), residual plots, predicted-vs-actual (log), error by continent, by anomaly vs normal year, with/without > 1 M ha · **two "honesty" experiments** (below) → `reports/model_evaluation.md` | How to read a low R²; why the anomaly split matters | Report generated by one command |

**The two honesty experiments.** These are your strongest slide and your strongest interview story.
1. **Leakage demo:** the same XGBoost with leaky features (`severity`, emissions, FRP, evacuations). Expected R² ≈ 0.97 or higher, because log CO₂ alone correlates 0.986 with log area. With the honest features, expected R² ≈ 0.05–0.15. Both are expectations until measured on Day 1. *"This is the score I could have shown you. It is meaningless, because none of these exist before the fire."*
2. **Split demo:** the same honest model under a random split vs the chronological split. Shows how much a random split inflates the score.

Both must be labelled **"for demonstration, not a candidate model"** and kept in a separate script (`experiments/leakage_demo.py`) so they never touch the production pipeline.

### Day 2: Saturday 20 Dec, serve, connect, present

| Step | Build | Understand | Done when |
|---|---|---|---|
| **7. Inference + API** (2 h) | `src/pyra/inference/predictor.py` (loads the pipeline once) · `src/pyra/api/schemas.py` (Pydantic: lat ∈ [−90, 90], date, categorical enums from the training data) · `src/pyra/api/main.py`: `GET /`, `GET /health`, `GET /model/info` (returns the model card), `POST /predict` → `{estimated_median_ha, interval_ha?, disclaimer}` · CORS for the dashboard · model loaded in the FastAPI `lifespan` | Why loading at start-up; why Pydantic validation; why the API has **no** preprocessing code of its own | `/docs` page works; 3 API tests pass (`tests/test_api.py` with `TestClient`) |
| **8. Dashboard wiring** (1.5 h) | Replace `use-prediction-demo.ts` with a `fetch` to `POST /predict`; show the estimate **with its uncertainty and the disclaimer** ("conditional on a fire occurring · synthetic dataset · not a forecast") | Separation of concerns: the UI never computes ML | Live prediction from the dashboard |
| **9. Docker (optional)** (45 min, only if steps 1–8 are green) | `Dockerfile` for the API (slim Python image, copy `src/` + `models/`) | Why containers make "works on my machine" reproducible | `docker run` → `/health` OK |
| **10. Slides + rehearsal** (3 h, **protected time, do not skip**) | Deck (outline in §4) · record a **2-minute backup video** of the demo in case the live demo fails · rehearse twice with a timer | — | Full run-through under the time limit |

**Cut order if you fall behind:** drop Docker → drop the dashboard wiring (demo the API via `/docs` instead) → drop the leave-region-out CV. **Never cut** the evaluation report, the leakage demo or the rehearsal.

### Sunday 21 Dec: defence day
Morning: one final rehearsal. Check that the laptop runs `uvicorn` + `npm run dev` **offline**. Keep the backup video open in a tab.

---

## 4. Presentation outline (about 12–15 slides)

1. **Problem:** wildfire burned area; why a pre-fire estimate is useful.
2. **Framing:** regression conditional on a fire happening, not fire occurrence (no "no-fire" rows).
3. **Data:** 9,277 events, 42 regions, 2001–2026; target skew 31.7 → log.
4. **EDA highlights (R):** distributions, seasonality, VIF/`alias()` results.
5. **Audit 1, leakage:** `severity` = exact rule on the target; emissions ∝ area; evacuations derived from severity.
6. **Audit 2, provenance:** future-dated events, sine-wave ENSO, satellites before launch, area = 212 % of Washington. → "synthetic, treated as such".
7. **Feature policy:** the 3 questions (available before? interpretable? generalises?) → final feature table.
8. **Validation design:** chronological split + expanding-window CV; why not random.
9. **Models:** baselines → Linear → RF → XGBoost; pipeline diagram.
10. **Results:** honest metrics table + residual plot + anomaly vs normal years.
11. **The honesty slide:** leakage demo (expected ≈ 0.97+) and random split vs time split.
12. **Architecture:** domain / application / infrastructure / presentation → actual folders.
13. **Live demo:** dashboard → API → prediction with disclaimer.
14. **Limitations and next steps:** real data (FIRMS, ERA5, NOAA ONI), MLOps roadmap.
15. **Conclusion:** "a complete, honest, reproducible ML system, not just a high score."

### Questions the jury will likely ask, and the core of each answer

| Question | Core answer |
|---|---|
| "Your R² is very low. Did the project fail?" | No. It is the honest ceiling of the *pre-fire* information in this data. I show the near-perfect score I could have reported with leakage, and why it would be fake. A model must beat the per-region baseline, and I report by how much. |
| "Why not a random train/test split?" | Events in the same region and year share conditions; a random split puts near-duplicates on both sides. Here is the measured inflation. |
| "Why log-transform the target?" | Skew 31.7; the top 1 % of fires hold 52 % of the area. Log makes errors relative and training stable. Back-transforming gives the median, not the mean. |
| "Why exclude temperature and wind? They obviously matter for fires." | In reality yes, but nothing tells us *when* they were measured. If measured during the fire, they leak. In this data they show no signal at all, consistent with random generation. |
| "How do you know the data is synthetic?" | I don't *know*. I have strong evidence: events dated after the file was written, an ENSO that is an exact sine of the year, satellites used before launch. I treat it as unverified and say so. |
| "Why XGBoost / Random Forest?" | They capture non-linear region × season interactions that a linear model can't; the linear model is the interpretable baseline. |
| "VIF said no multicollinearity, so is everything fine?" | VIF diagnoses linear models only. It says nothing about leakage or availability, which were the real problems. |
| "How do you avoid training/serving mismatch?" | One sklearn `Pipeline` with preprocessing and model is saved as a single artefact; the API loads exactly that object. |
| "Can PYRA predict whether a fire will start?" | No. That needs no-fire observations. I state this in the API response and in the UI. |
| "What would you do with more time?" | Rebuild with real sources (FIRMS fires, ERA5 weather lagged before ignition, NOAA ONI), add MLflow tracking, DVC data versioning, CI tests, monitoring. |

---

## 5. Target architecture (minimal, clean, finishable in 2 days)

```
PYRA — Forest Intelligence Backend/
├── Data/wildfire_events.csv          # read-only source
├── src/pyra/
│   ├── config.py                     # paths, feature lists, split years, cut-off, seed
│   ├── domain/                       # Domain: PredictionInput/Output, feature policy
│   ├── data/      loader.py, validation.py           # Infrastructure: data access
│   ├── features/  engineering.py, preprocessing.py   # Infrastructure: transformations
│   ├── training/  split.py, train.py                 # Application: training use case
│   ├── evaluation/ metrics.py, report.py             # Application: evaluation use case
│   ├── inference/ predictor.py                       # Application: prediction use case
│   └── api/       main.py, schemas.py                # Presentation: FastAPI
├── experiments/leakage_demo.py       # demonstrations only, never production
├── investigations/                   # audits (already exists)
├── models/                           # pyra_v1.joblib + model_card.json (git-ignored binaries)
├── reports/                          # audit, provenance, model_evaluation
├── tests/                            # features, split, API
└── docs/workmap.md                   # this file
```

How it maps to the specification's four layers: **Domain** = `domain/` · **Application** = `training/`, `evaluation/`, `inference/` · **Infrastructure** = `data/`, `features/`, model files · **Presentation** = `api/`.

---

## 6. Career layer: turn PYRA into a portfolio asset

**During the 2 days (costs almost nothing):**
- Public or private GitHub repo with clean commits, a README that opens with the one-sentence story, and links to the three reports.
- A **model card** (`models/model_card.json` + a short section in the README) and a **data card** (a summary of the provenance report). Recruiters in ML and MLOps recognise both.

**After the defence (21 Dec → January), in this order:**
1. **MLflow** for experiment tracking: log every run (params, metrics, artefact). Week 1.
2. **CI with GitHub Actions**: `pytest` + `ruff` on every push. Week 1.
3. **DVC** (or at least a pinned data hash) for data versioning. Week 2.
4. **Docker Compose** (API + dashboard) and deployment to a free tier (Render / Railway / Fly.io). Week 2.
5. **Monitoring**: request logging, input-drift check on `/predict` inputs vs training distribution. Week 3.
6. **The real-data version (the career-maker):** rebuild the dataset from NASA FIRMS (fires), ERA5 (weather, explicitly lagged before ignition), NOAA ONI and a land-cover map, then re-run the *same* pipeline. This turns "a school project on synthetic data" into "an end-to-end geospatial ML system on real data". Weeks 3–6.

**Interview stories this project gives you** (rehearse them in STAR form):
- *Data leakage:* "I found that the most predictive feature was an exact function of the target…"
- *Data quality / skepticism:* "I proved the dataset was very likely synthetic using file metadata and an external NOAA comparison…"
- *Validation design:* "I measured how much a random split inflated performance…"
- *Engineering:* "Training and serving share one pipeline object, so there is no train/serve skew…"

---

## 7. Learning checklist: concepts to own before the defence

Tick each one when you can explain it in 30 seconds without notes.

- [ ] Data leakage (target leakage vs train/test contamination)
- [ ] Why the task is conditional regression and not occurrence prediction
- [ ] `log1p` / `expm1` and why the back-transform gives a median
- [ ] Chronological split, expanding-window CV, leave-region-out CV
- [ ] Bias–variance; why trees beat linear models on interactions
- [ ] RMSE vs MAE vs R², and why R² in hectares misleads here
- [ ] sklearn `Pipeline`, `ColumnTransformer`, fit-on-train-only
- [ ] Cyclical encoding of time
- [ ] VIF: what it diagnoses and what it doesn't
- [ ] FastAPI start-up loading, Pydantic validation, CORS
- [ ] Clean architecture layers mapped to your folders
- [ ] Each evidence item for "synthetic dataset"
