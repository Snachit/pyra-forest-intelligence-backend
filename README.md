# PYRA — Forest Intelligence · Backend

> I set out to predict wildfire burned area **before ignition**. My audit showed that the most predictive columns leak the answer and that the dataset is very likely synthetic. So PYRA is built as a **leakage-free, time-validated** ML pipeline and API that reports honestly what can and cannot be predicted.

**Status (19 Dec 2026):** audits complete · prediction API done · dashboard integration next · API planned. See [`docs/workmap.md`](docs/workmap.md) for the plan and [`docs/build_log.md`](docs/build_log.md) for what each step built and why.

---

## What PYRA does, and does not do

| PYRA does | PYRA does not |
|---|---|
| Estimate the **burned area of a wildfire, given that a fire occurs** (regression on `burn_area_hectares`) | Predict **whether** a fire will start: the data contains no "no-fire" observations |
| Use only information plausibly available **before ignition** | Use post-event columns (severity, emissions, duration, evacuations, …) |
| Serve predictions through a FastAPI REST API | Claim real-world forecasting skill: the dataset is of **unverified, likely synthetic** origin |

## Dataset

| Property | Value |
|---|---|
| File | `Data/wildfire_events.csv` (not committed, see [`Data/README.md`](Data/README.md)) |
| Size | 9,277 wildfire events × 39 columns, 42 regions, 2001–2026 |
| Target | `burn_area_hectares` (modelled as `log1p`) |
| SHA-256 | `c2daba4a11ef61f6ce0ca8f729624cbf620b316ccfeee32b9dff3c3604b8222c` |
| Provenance | **Unverified**. Strong evidence it is synthetic ([provenance report](reports/dataset_provenance.md)) |

## Reports

| Report | Content |
|---|---|
| [`docs/equipe_fr/`](docs/equipe_fr/) | **Pour l'équipe (français, Markdown + PDF) :** `guide_equipe_fr` (tout le projet, résultats, pièges, questions du jury) , `analyse_R_fr` (l'EDA en R expliquée) et `fiche_oral_multivariee_fr` (l'analyse multivariée en 5 points, pour l'oral) |
| [`docs/complete_project_guide.md`](docs/complete_project_guide.md) | **Everything in one file:** ideas, data, every function explained simply, results, defence Q&A |
| [`docs/study_guide.md`](docs/study_guide.md) | **Read first:** the whole project in plain words: why 6 features, how the model behaves, 10 jury questions |
| [`eda/`](eda/README.md) | **Start here:** the EDA explained in 6 short chapters with figures, including what was cleaned and why |
| [`reports/dataset_audit.md`](reports/dataset_audit.md) | Columns, quality, target distribution, leakage classification, split strategy |
| [`reports/dataset_provenance.md`](reports/dataset_provenance.md) | Origin, authenticity evidence, measurement timing, suspicious records |
| [`reports/split_and_baselines.md`](reports/split_and_baselines.md) | Chronological split and baseline scores (generated) |
| [`reports/model_selection.md`](reports/model_selection.md) | Tuned candidates vs baselines on 2021–2022, with bootstrap intervals (generated) |
| [`docs/how_the_model_works.md`](docs/how_the_model_works.md) | **The model's inputs, a worked prediction step by step, and how to call the API** |
| [`docs/how_to_test.md`](docs/how_to_test.md) | **How everything is tested, and how the model was chosen without over/underfitting** |
| [`reports/model_diagnostics.md`](reports/model_diagnostics.md) | Training vs validation error for all 22 settings, validation and learning curves, confusion matrix (generated) |
| [`reports/final_evaluation.md`](reports/final_evaluation.md) | **Final result** on the untouched test years 2023–2026 (generated) |
| [`reports/experiments.md`](reports/experiments.md) | Leakage ladder, random vs by-year split, add-on features (generated) |
| [`investigations/provenance_checks.py`](investigations/provenance_checks.py) | Read-only script reproducing the provenance numbers |

## Project layout

```
.
├── Data/              # dataset location (CSV not committed)
├── eda/               # the EDA explained: 6 chapters, figures, rebuilt R script
├── experiments/       # deliberate rule-breaking demos (leakage, random split); never imported by src/
├── runs/              # run log: one folder per training / diagnostics / evaluation / experiment run
├── src/pyra/
│   ├── api/
│   │   ├── main.py        # FastAPI app: /, /health, /model/info, /regions, /predict, /predict/region
│   │   └── schemas.py     # Pydantic request/response models
│   ├── tracking/run_log.py # experiment log (runs/)
│   ├── inference/
│   │   └── predictor.py   # prediction use case (checks, warnings, 80 % range), no web code
│   ├── config.py          # paths (anchored on the code, PYRA_DATA_PATH override) + experiment settings
│   ├── domain/
│   │   └── feature_policy.py  # role of every column (core / ablation / split / excluded) + reason
│   ├── data/
│   │   ├── loader.py      # read the CSV, checksum, clear error if missing
│   │   └── validation.py  # schema, types, ranges, ids, dates, known issues
│   ├── features/
│   │   ├── engineering.py     # future-date filter, cyclical day of year, hemisphere
│   │   └── preprocessing.py   # sklearn pipeline: engineer → scale / one-hot (linear | tree)
│   ├── training/
│   │   ├── dataset.py         # load → validate → row policy (single starting point)
│   │   ├── split.py           # chronological split + expanding-window CV folds
│   │   ├── baselines.py       # global / per-region baselines
│   │   ├── run_baselines.py   # step-4 use case → reports/split_and_baselines.md
│   │   ├── models.py          # Ridge / RandomForest / XGBoost candidates + log target
│   │   └── train.py           # step-5 use case: tune → compare → select → save
│   ├── evaluation/
│   │   ├── metrics.py         # log-scale, factor-of-2/10 and hectare metrics
│   │   ├── significance.py    # cluster bootstrap (is a difference real?)
│   │   ├── final_evaluation.py# step-6 use case: one evaluation on the test years
│   │   ├── diagnostics.py     # over/underfitting: train vs CV error, validation + learning curves
│   │   ├── size_classes.py    # size-class confusion matrix for a regression model
│   │   ├── plots.py           # report figures (matplotlib, dev only)
│   │   └── report.py          # Markdown table helper
│   └── persistence/
│       └── model_store.py     # save/load model + model card
├── tests/             # pytest suite
├── docs/              # workmap and project documentation
├── investigations/    # read-only audit scripts
├── reports/           # audit and evaluation reports
├── pyproject.toml     # makes `pyra` an installable package
├── Dockerfile         # multi-stage, multi-architecture image (amd64 + arm64)
├── compose.yaml       # run the API; `docker buildx bake` builds both architectures
├── requirements.txt       # direct runtime dependencies
├── requirements-dev.txt   # notebooks / plotting tools
└── requirements-lock.txt  # full pinned environment (pip freeze)
```

`models/pyra_v1.model_card.json` describes the trained model (the `.joblib` file is regenerated by training).
Final evaluation, inference and the full API are added in the next steps.

## Setup

Requires Python 3.15 (the tested version).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt   # or: pip install -r requirements-lock.txt
pip install -e .                                          # makes `import pyra` work from any folder
brew install libomp                                       # macOS only: OpenMP runtime needed by XGBoost
# then place wildfire_events.csv in Data/ (see Data/README.md)
```

Check the dataset and run the tests:

```bash
python -m pyra.data.loader              # location, shape, checksum, validation report
python -m pyra.features.preprocessing   # features produced for each model family
python -m pyra.training.run_baselines   # split summary + baseline scores
python -m pyra.training.train           # tune, select and save the model (~12 s)
python -m pyra.evaluation.final_evaluation   # one evaluation on the test years
python experiments/run_experiments.py   # leakage / split / add-on experiments
python -m pyra.evaluation.diagnostics   # over/underfitting diagnostics
python -m pytest -q
```

## Docker

```bash
docker compose up --build -d     # API on http://localhost:8000 (docs at /docs)
docker compose run --rm api python -m pyra.data.loader
docker compose down
docker buildx bake --load        # build linux/amd64 + linux/arm64
```

The dataset (`./Data`, read-only) and models (`./models`) are mounted, not baked into the image.
Train once locally (`python -m pyra.training.train`) so `models/pyra_v1.joblib` exists before starting the container.
The dashboard origin allowed by CORS is set with `PYRA_CORS_ORIGINS` (default `http://localhost:3000`).

Reproduce the provenance checks (works from any directory):

```bash
.venv/bin/python investigations/provenance_checks.py
```

## Related folders (outside this repository)

- `../PYRA — Forest Intelligence/`: Next.js dashboard (separate repository)
- `../EDA/`: exploratory analysis in R (univariate, bivariate, multivariate) and a Python notebook
