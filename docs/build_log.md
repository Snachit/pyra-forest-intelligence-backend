# PYRA: Build Log (what was built, why, and how it connects)

One entry per step, added when the step is finished. Each entry answers the project's five questions: **what** it does, **why** we need it, **how** it works, **which module** is responsible, and **how it connects** to the rest. Each entry ends with a short line you can use at the defence.

| Step | Date | Commit | Summary |
|---|---|---|---|
| 0 | 17 Dec | (reports) | Dataset audit and provenance investigation |
| 1 | 19 Dec | `00193a3` | Repository setup |
| 2 | 19 Dec | `c6a183e` | Config, feature policy, loader, validation |
| 2b | 19 Dec | see git log | Docker (multi-architecture) + Compose, API skeleton, this log |

---

## Step 0: Dataset audit and provenance (before any code)

**What.** Two reports: `reports/dataset_audit.md` (columns, quality, target, leakage, split strategy) and `reports/dataset_provenance.md` (origin, authenticity, measurement timing), plus the read-only script `investigations/provenance_checks.py`.

**Why.** A model is only as honest as its inputs. The audit found that the most predictive columns are **derived from the target**: `severity` is an exact threshold rule on burned area and fire radiative power, emissions are burned area times a factor, and evacuations follow from severity. The provenance investigation found strong evidence that the dataset is **synthetic**: events dated after the file was written, an `enso_phase` that is a sine wave of the year, satellites used before launch, and a fire larger than the state it burned in.

**How.** Descriptive statistics, Spearman correlations, η² (share of variance explained by a grouping), exact-rule search, file metadata, and a comparison with NOAA's official ENSO index. No model was trained.

**Connects to.** Every later step: the feature policy (step 2) encodes the audit's decisions, and the README and API state the dataset's limits.

> **Defence line:** "Before training anything I audited every column. Six groups of columns leak the answer, and the data is very likely synthetic, so I designed the pipeline around that."

---

## Step 1: Repository setup

**What.** A git repository with `.gitignore`, `README.md`, `Data/README.md`, and requirements split into three files.

**Why.**
- **Version control** is the base of reproducibility: every result can be traced to an exact version of the code.
- **The CSV is not committed.** Its provenance and licence are unknown, so publishing it would be risky. Instead, its **SHA-256 fingerprint** is recorded, so anyone can check they have the identical file.
- **Requirements, split by purpose:**

| File | Content | Used for |
|---|---|---|
| `requirements.txt` | 9 direct runtime dependencies, pinned | running the pipeline and API |
| `requirements-dev.txt` | Jupyter, plotting, pytest | development only |
| `requirements-lock.txt` | the original full `pip freeze` (128 packages) | rebuilding the exact environment |

**How.** `git init -b main`; ignore rules for `.venv/`, caches, `.DS_Store`, `Data/*.csv`, `models/*.joblib`.

> **Defence line:** "The repository records the exact data fingerprint and the exact dependency versions, so anyone can reproduce my results."

---

## Step 2: Config, feature policy, loader, validation

**What and where.**

| Module | Layer | Responsibility |
|---|---|---|
| `src/pyra/config.py` | Configuration | Paths and experiment settings, in one place |
| `src/pyra/domain/feature_policy.py` | **Domain** | The role of each of the 39 columns, with a reason |
| `src/pyra/data/loader.py` | Infrastructure | Read the CSV. Nothing else. |
| `src/pyra/data/validation.py` | Infrastructure | Check the data matches the pipeline's assumptions |
| `pyproject.toml` | Packaging | Makes `pyra` importable from anywhere |
| `tests/` | Quality | 23 tests proving the safeguards work |

**Why and how, module by module.**

- **`config.py`:** *Paths are anchored on the code file, not on the terminal's folder.* `Path(__file__).resolve().parents[2]` always points to the backend root, wherever you start Python from (terminal, notebook, API server, tests, Docker). The environment variable `PYRA_DATA_PATH`, set in the shell or a git-ignored `.env`, can point to another copy of the data. Experiment settings (cut-off date, split years, random seed) also live here, so every experiment can state exactly which settings it used.
- **`feature_policy.py`:** *Which columns may be used before ignition is a business rule, so it lives in the domain layer.* Each column has exactly one role:
  - **target**: the value to predict;
  - **core input**: used by the main model;
  - **ablation input**: tested only in labelled side experiments;
  - **split**: used to split or filter, never as input;
  - **excluded**: never used, with the reason.

  If a column is given two roles by mistake, the module refuses to load.
- **`loader.py`:** *One way to read the data, shared by everything.* It parses dates strictly, so a malformed date raises an error instead of becoming a silent `NaT`. It computes the file's SHA-256. If the file is missing, the error shows the full resolved path and how to fix it.
- **`validation.py`:** *A model trained on silently broken data gives silently wrong answers.* Eight checks: expected columns, types, missing values, physical ranges (latitude, longitude, month, day of year, target > 0), unique IDs, `date` agreeing with `year`/`month`/`day_of_year`, **columns without a role in the feature policy**, and the checksum. Problems are reported at two levels:
  - **error**: an assumption is broken, and training must stop;
  - **warning**: a known, documented issue handled later (e.g. the 8 future-dated events).
- **Tests:** each check is proven by feeding it a deliberately broken copy of the data (a dropped column, latitude = 123, a duplicated ID, …).

**How it connects.**

```
config ──► loader.load_raw_dataset() ──► validation.validate_dataset() ──► features (step 3) ──► training
                                                  ▲ uses
                                    feature_policy (domain)
```

Dependencies point **inward**: infrastructure (`data/`) uses the domain (`feature_policy`), never the other way round. That is the core rule of clean architecture.

**Check it yourself.**

```bash
.venv/bin/python -m pyra.data.loader   # works from any folder
.venv/bin/python -m pytest -q
```

> **Defence line:** "Before any model sees the data, it passes a validation step. Every column has an explicit role with a reason, and a column without a role stops the pipeline. Leakage can't creep in by accident."

---

## Step 2b: Docker (multi-architecture), Compose, API skeleton

**What.**

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage image for the backend |
| `compose.yaml` | Runs the API with the dataset and models mounted; also defines the multi-architecture build |
| `.dockerignore` | Keeps `.venv`, `.git`, data, reports and tests out of the image |
| `src/pyra/api/main.py` | Minimal FastAPI app (`GET /`, `GET /health`), so the container can be tested. `/predict` comes in step 7. |

**Why.**
- **Docker** packages the code, the exact Python version and every library into one image. "It works on my machine" becomes "it works on any machine".
- **Multi-architecture** means one image name containing two builds: `linux/amd64` (Intel/AMD servers, most clouds, most classmates' PCs) and `linux/arm64` (Apple Silicon Macs, AWS Graviton). Docker automatically pulls the right one.
- **Compose** describes how to run the container (ports, volumes, environment) in a file instead of a long command. The dashboard will be added to it as a second service later.

**How the Dockerfile works.**
1. **Stage 1, `builder`:** creates a virtual environment and installs `requirements.txt`. The requirements are copied *before* the code, so Docker reuses this slow layer until dependencies change.
2. **Stage 2, `runtime`:** a fresh slim Python image that receives only the finished environment and `src/`. Compilers, pip caches and build files are left behind, so the image is smaller and safer.
3. **Security and correctness details:**
   - runs as a **non-root user** (`pyra`, uid 10001);
   - the dataset is mounted **read-only** (`./Data:/app/Data:ro`), so the container physically cannot modify it (verified: `touch` fails);
   - a **HEALTHCHECK** calls `/health` every 30 s;
   - `PYTHONPATH=/app/src` keeps the same folder layout as on your Mac, so `config.BACKEND_ROOT` resolves to `/app` with no code change.
4. **Smaller image:** on Linux, `xgboost` pulls in about 200 MB of NVIDIA GPU libraries that PYRA never uses. The container installs the official CPU-only build `xgboost-cpu` (same version, same `import xgboost`). This took the image from 1.35 GB to 808 MB on disk, about 172 MB to download per architecture.
5. **Not in the image:** the dataset (unknown licence) and trained models (they change without rebuilding). Both are mounted at run time.

**How multi-architecture works.** The `x-bake` block in `compose.yaml` lists both platforms. `docker buildx bake` reads it and builds both; Docker Compose ignores `x-` fields, so `docker compose up` stays fast and builds only for your own CPU. The `amd64` build is emulated on an Apple Silicon Mac. It took about 1 minute.

**Verified.**

```
docker buildx bake --load
pyra-backend:0.1.0
├─ linux/amd64   → python reports x86_64, xgboost 3.4.1 ok
└─ linux/arm64   → python reports aarch64, xgboost 3.4.1 ok
curl localhost:8000/health → {"status":"ok"}
docker compose run --rm api python -m pyra.data.loader → Validation PASSED, checksum expected
```

**Commands.**

```bash
docker compose up --build -d          # start the API → http://localhost:8000/docs
docker compose run --rm api python -m pyra.data.loader
docker compose down                   # stop
docker buildx bake --load             # build amd64 + arm64
```

> **Defence line:** "The backend ships as one multi-architecture image that runs identically on Intel and ARM machines, as a non-root user, with the dataset mounted read-only."
