# sentilliQ

**Release status** — Local investigation workflows are available. Public launch still needs
commercially reviewed core models, hosted weights, an HTTPS backend and a staging rehearsal.
See the [deployment guide](docs/DEPLOYMENT_GUIDE.md) and the
[pre-fix release audit](docs/RELEASE_REVIEW_2026-12-13.md).

**sentilliQ** is an explainable multimodal AI and media-forensics platform for inspecting **English news text, standard images, memes, social-media screenshots, and short videos (up to 300 seconds and 50 MB)** for linguistic credibility risk, visual manipulation/deepfake cues, extracted text signals, and geospatial provenance.

> **Epistemic Scope Guardrail**: Outputs are probabilistic linguistic and forensic indicators—not real-time breaking-news fact verification. Unavailable, unconfigured, or insufficient-input modules are reported transparently and **never** penalize the fused risk score (`overall_risk_score` becomes `null` with `risk_tier: "inconclusive"` when zero modalities produce a predictive result).

---

## Core Capabilities

| Pillar | Package | What It Does |
| :--- | :--- | :--- |
| **Natural Language Processing (NLP)** | `ai/nlp/` | Linguistic credibility scoring, optional media-bias (`Left` / `Center` / `Right`) and loaded-language estimation, margin confidence with `< 0.50` `"uncertain"` gating, a `>= 15` alphabetic-token floor, leave-one-sentence-out occlusion explanations, and spaCy NER (`GPE`, `LOC`, `FAC`). |
| **Computer Vision & Video Forensics** | `ai/vision/` | Magic-byte and Pillow image validation, JPEG Error Level Analysis (ELA), EXIF/GPS, OpenCV video keyframe sampling capped at 30 frames, YuNet face detection, and local visual manipulation and deepfake indicators. |
| **Optical Character Recognition (OCR)** | `ai/ocr/` | Offline-capable EasyOCR (`CRAFT` + `CRNN`) extraction across images, memes, screenshots, and video keyframes with modality-aware preprocessing, social/device UI-chrome stripping, `>= 0.65` confidence filtering, `>= 0.85` fuzzy cross-frame deduplication, and handoff to NLP. |
| **Geospatial Intelligence** | `ai/geolocation/` | Place-name normalization, `GPE`/`LOC`/`FAC` extraction, word-boundary context disambiguation with near-tie refusal, tiered in-memory + SQLite geocoding cache, rate-limited OpenStreetMap Nominatim lookup, EXIF GPS merging, and coordinate conflict detection. |
| **Score Fusion & Calibration** | `ai/fusion/` | Configurable, temperature-calibrated aggregation (default experimental base weights: **NLP 50%**, **Vision 35%**, **OCR / Cross-Modal 15%**) with OCR double-counting prevention, active-only weight renormalization, and strict non-penalization of unavailable modules. |
| **FastAPI Backend & Persistence** | `backend/` | Async-safe orchestration (`asyncio.to_thread` with shared Vision + OCR stage deadlines), SHA-256 submission deduplication cache, PostgreSQL 16 + SQLAlchemy 2.0 + Alembic migrations, path-confined `/media/ela/{id}.png` artifact serving, structured JSON logging (`X-Request-ID`), and canonical `ErrorResponse` envelopes. |
| **React + TypeScript + Leaflet UI** | `frontend/` | Dark/light workspace with Overview dashboard, Text / Image / Video submission workflows, modular Analysis Results with ELA heatmap & sentence attribution, interactive Leaflet Geography map with provenance markers, paginated/searchable History explorer, and About page. |

---

## System Architecture

```mermaid
flowchart TD
    UI["React + TypeScript + Tailwind + Leaflet SPA (frontend/)"] -->|"REST JSON / Multipart + Proxy"| API["FastAPI Gateway & AnalysisOrchestrator (backend/)"]
    API -->|"Persist Reports, Module Results & Locations"| DB["PostgreSQL 16 / SQLAlchemy 2.0 + Alembic"]
    API -->|"Store Derivative ELA PNGs"| STORE["Media Storage (MEDIA_STORAGE_DIR)"]

    API -->|"Shared 1 fps Keyframes (Video) / Image Bytes"| VIS["VisionService (ai/vision/)"]
    API -->|"Shared Keyframes / Image Bytes"| OCR["OCRService (ai/ocr/)"]
    OCR -->|"Cleaned OCR Text"| HANDOFF["OCRNLPHandoffService"]
    HANDOFF -->|"user_text + ocr_text"| NLP["NLPService (ai/nlp/)"]
    VIS -->|"EXIF GPS"| GEO["GeolocationService (ai/geolocation/)"]
    NLP -->|"NamedEntity[] (GPE/LOC/FAC)"| GEO

    NLP --> FUSION["FusionService (ai/fusion/)"]
    VIS --> FUSION
    OCR --> FUSION
    GEO --> FUSION
    FUSION -->|"AnalysisResponse (v1.0.0)"| API
```

---

## Repository Structure

```text
sentilliQ/
├── ai/                  # Domain-isolated AI packages (base, nlp, vision, ocr, geolocation, fusion)
├── backend/             # FastAPI service, SQLAlchemy ORM, Alembic migrations, pyproject.toml, backend tests
├── datasets/            # Gitignored raw/processed datasets + .gitkeep placeholders
├── docker/              # Containerization files (Dockerfiles, Compose manifests, proxies, ignore files)
├── docs/                # Architecture, contracts, database guide, module specs, QA/test/bug/perf reports
├── frontend/            # React 18 + TypeScript + Vite + Tailwind + Leaflet SPA and Vitest suite
├── model_artifacts/     # Model registry manifest (registry.yaml), model cards/metrics, gitignored binaries
├── scripts/             # Cross-platform setup, dev server, formatting, and verification scripts (.ps1 / .sh)
├── shared/              # Zero-dependency domain constants, exceptions, Pydantic contracts, and Protocols
├── tests/               # Cross-cutting unit, OpenAPI/TS contract parity, and system/security QA tests
├── .env.example         # Environment configuration template
├── LICENSE              # MIT License
└── README.md
```

---

## Prerequisites

- **Python**: `3.11` or `3.12` (recommended on Windows: `py -3.12`; `backend/pyproject.toml` supports `>=3.11,<3.14`)
- **Node.js**: `24 LTS` (with `npm`), matching the CI and Netlify build environments
- **PostgreSQL**: `16` (optional for basic process liveness `/api/v1/health/live`; required for analysis persistence, history, and `/api/v1/health/ready` database checks)
- **FFmpeg / FFprobe**: Recommended for video metadata probing (with OpenCV fallback built into `ai/vision/video/probe.py`)

---

## Quick Start

### 1. Initialize Environment & Dependencies

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

Linux / macOS:

```bash
bash scripts/setup.sh
```

This creates `.env` from `.env.example` if needed, creates the backend Python virtual environment,
installs `backend[dev,nlp]`, and installs the locked frontend dependencies with `npm ci`.

> **Note (Windows + Google Drive)**: When the repository sits on a Google Drive mounted drive (`G:\`), the PowerShell helper (`scripts/_common.ps1`) automatically places the Python virtual environment in `%LOCALAPPDATA%\multimodal-misinfo-fyp\backend-venv` and syncs the frontend workspace (`node_modules`) to `%LOCALAPPDATA%\multimodal-misinfo-fyp\frontend-workspace` (overridable via `BACKEND_VENV_DIR` and `FRONTEND_WORK_DIR`) to avoid cloud-sync file locks.

### 2. Provision PostgreSQL & Run Alembic Migrations

Start PostgreSQL 16 (for example via Docker):

```powershell
docker run -d `
  --name misinfo-postgres `
  -e POSTGRES_USER=postgres `
  -e POSTGRES_PASSWORD=YOUR_LOCAL_PASSWORD `
  -e POSTGRES_DB=misinfo_db `
  -p 5432:5432 `
  postgres:16-alpine
```

Update `POSTGRES_*` or `DATABASE_URL` inside `.env` (never commit `.env` or real passwords), then apply the schema migration (`20261127_0001_initial_postgresql_schema.py`):

Windows (PowerShell):

```powershell
. .\scripts\_common.ps1
$VenvPython = Join-Path (Get-BackendVenvDir -RepoRoot $PWD) "Scripts\python.exe"
Push-Location backend; & $VenvPython -m alembic upgrade head; Pop-Location
```

Linux / macOS:

```bash
cd backend && ../.venv/bin/python -m alembic upgrade head
```

See [docs/DATABASE_SETUP.md](docs/DATABASE_SETUP.md) for native PostgreSQL provisioning and troubleshooting.

### 3. Run Backend & Frontend

**Backend API (`http://127.0.0.1:8000`)**:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/dev-backend.ps1
```

```bash
bash scripts/dev-backend.sh
```

**Frontend Dev Server (`http://127.0.0.1:5173`)**:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/dev-frontend.ps1
```

```bash
bash scripts/dev-frontend.sh
```

Vite proxies `/api` and `/media` to `VITE_BACKEND_PROXY_TARGET` (default `http://127.0.0.1:8000`).

#### Running on an 8 GB laptop

For local CPU inference, these settings in the repository's `.env` give the models time
to load and keep the browser timeout above the backend deadline.

```dotenv
LOW_MEMORY_INFERENCE=true
WARMUP_ON_STARTUP=true
MODULE_TIMEOUT_SECONDS=120
VERIFICATION_TIMEOUT_SECONDS=120
TEXT_ANALYSIS_TIMEOUT_SECONDS=260
URL_ANALYSIS_TIMEOUT_SECONDS=260
IMAGE_ANALYSIS_TIMEOUT_SECONDS=260
VIDEO_ANALYSIS_TIMEOUT_SECONDS=360
```

Restart the backend after editing `.env`. Wait for the log entry
`Text model warmup completed` before the first investigation and check for model
warnings. In development, `/api/v1/health/ready` can report `inference: unchecked`
while models are still loading. A disconnected database prevents reports from being saved.

Low-memory mode uses the primary NLI classifier in small batches, reads up to three
publisher articles directly per enrichment pass, and returns up to six evidence passages.
The smaller search may miss relevant evidence. Urdu translation, vision, and OCR
load when requested, so their first use may take longer.

### Alternative: Docker Compose

```powershell
# Development stack (PostgreSQL + backend + frontend behind nginx)
docker compose -f docker/docker-compose.dev.yml up --build

# Production requires the release prerequisites in docs/DEPLOYMENT_GUIDE.md.
# Configure PUBLIC_HOST, POSTGRES_PASSWORD and the reviewed artifact sources first.
$env:POSTGRES_PASSWORD = "YOUR_LOCAL_PASSWORD"
docker compose --env-file .env -f docker/docker-compose.prod.yml up -d --build
```

The [backend image](docker/backend.Dockerfile) runs Python 3.12, ffmpeg and Alembic.
The [frontend image](docker/frontend.Dockerfile) uses Node 24 for the build, nginx for
development and [Caddy](docker/Caddyfile) for production HTTPS and same-origin routing.

---

## API Overview & Frontend Routes

### Backend Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Service discovery metadata and docs/health URLs |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Interactive OpenAPI v3 documentation |
| `GET` | `/api/v1/health` | Service status summary (`X-Request-ID` header included) |
| `GET` | `/api/v1/health/live` | Dependency-free process liveness probe |
| `GET` | `/api/v1/health/ready` | Database, registry and required inference checks in staging and production |
| `GET` | `/api/v1/health/db` | PostgreSQL ping latency and status check |
| `POST` | `/api/v1/analyze/text` | Analyze English text (`50–10,000` chars) via NLP -> Geolocation -> Fusion |
| `POST` | `/api/v1/analyze/url` | Extract and analyze a supported HTTP(S) article |
| `POST` | `/api/v1/verify` | Retrieve cited evidence for a submitted claim |
| `POST` | `/api/v1/analyze/image` | Analyze uploaded image, meme, or screenshot (`JPEG`/`PNG`/`WebP`, `<= 10 MB`) |
| `POST` | `/api/v1/analyze/video` | Analyze short video clip (`MP4`/`WebM`, up to 50 MB and 300 seconds) |
| `GET` | `/api/v1/analyses` | Paginated & filterable analysis history (`input_type`, `status`, `risk_tier`, `search`) |
| `GET` | `/api/v1/analyses/{analysis_id}` | Fetch full persisted `AnalysisResponse` report by UUID |
| `DELETE` | `/api/v1/analyses/{analysis_id}` | Delete analysis record and associated derivative media artifacts |
| `GET` | `/media/ela/{analysis_id}.png` | Serve a path-confined ELA PNG heatmap for an existing analysis |

### Frontend Pages

- `/` (`Overview`): KPI counts, input/risk breakdown charts, and backend/model readiness indicators
- `/analyze/text`: English claim or article credibility & geolocation analysis
- `/verify`: Claim investigation with cited evidence and explicit uncertainty
- `/analyze/url`: URL extraction and analysis
- `/analyze/image`: Standard image, meme, and social screenshot upload with dimension/type validation
- `/analyze/video`: Short video upload up to 300 seconds and 50 MB with bounded keyframe sampling
- `/results` & `/results/:analysisId`: Modular report breakdown, ELA heatmap link, sentence attribution, and model origin badges
- `/map`: Interactive Leaflet geospatial map displaying resolved locations (`user_text`, `ocr_text`, `exif_gps`)
- `/history`: Paginated/searchable past analyses with detail view and delete confirmation
- `/about`: Pipeline modules, result provenance labels, and known system limitations

---

## Model Artifacts, Registry & Training

Large binary weights (`*.pt`, `*.pth`, `*.onnx`, `*.bin`, `*.safetensors`, `*.ckpt`) and datasets (`datasets/raw/*`, `datasets/processed/*`) are excluded from Git via `.gitignore`. Model resolution is driven by [model_artifacts/registry.yaml](model_artifacts/registry.yaml).

- **Registered NLP Credibility Artifact (`tinybert-4l-liar-binary`)**:
  - Fine-tuned from `huawei-noah/TinyBERT_General_4L_312D` using [ai/nlp/training/configs/credibility_liar_binary_cpu.yaml](ai/nlp/training/configs/credibility_liar_binary_cpu.yaml) on the `LIAR_BINARY` split (`8,136` train / `1,031` valid / `1,013` test after cross-split leakage removal) and calibrated on validation data (`temperature = 1.3`).
  - Metadata, tokenizer, calibration, and test evaluation artifacts (`model_card.json`, `calibration.json`, `eval_test.json`, `eval_test.md`, `training_log.json`, `tokenizer.json`) are committed under [model_artifacts/nlp/tinybert-4l-liar-binary/](model_artifacts/nlp/tinybert-4l-liar-binary/).
  - The weight binary (`model.safetensors`) is gitignored. On a fresh clone without local weights, `NLPService` catches the missing/unverified weights cleanly and reports `unavailable_model` without crashing or penalizing scores.

### Optional Training & Baseline Download Commands

Run commands from the repository root with `PYTHONPATH=.` using the backend virtual environment Python:

```powershell
# Re-train NLP credibility model from a YAML recipe (requires LIAR TSV files in datasets/raw/liar/)
python -m ai.nlp.training.train_classifier --config ai/nlp/training/configs/credibility_liar_binary_cpu.yaml

# Register an evaluated NLP model directory with SHA-256 verification
python -m ai.nlp.training.register_model --role nlp_credibility --model-dir model_artifacts/nlp/tinybert-4l-liar-binary

# Opt-in baseline downloads (NLP bias, Vision YuNet/ViT, EasyOCR weights)
python -m ai.nlp.models.download --preset political-bias-bert
python -m ai.vision.models.download --preset yunet-face-detector
python -m ai.ocr.engines.download --languages en
```

Additional recipes live in [ai/nlp/training/configs/](ai/nlp/training/configs/) and [ai/vision/training/configs/](ai/vision/training/configs/).

---

## Testing, Linting & Formatting

Run the full cross-stack verification suite (**Ruff format/lint, Pytest, Prettier check, ESLint, TypeScript typecheck, Vite build, and Vitest**):

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/check.ps1
```

Linux / macOS:

```bash
bash scripts/check.sh
```

Auto-format Python and frontend sources:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/format.ps1
```

```bash
bash scripts/format.sh
```

---

## Documentation

- **System & Architecture**: [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) | [docs/TECHNOLOGY_STACK.md](docs/TECHNOLOGY_STACK.md) | [docs/TECHNICAL_DECISIONS.md](docs/TECHNICAL_DECISIONS.md) | [docs/SYSTEM_WORKFLOW.md](docs/SYSTEM_WORKFLOW.md) | [docs/COMPONENT_DIAGRAM.md](docs/COMPONENT_DIAGRAM.md)
- **Contracts & Database**: [docs/API_CONTRACTS.md](docs/API_CONTRACTS.md) | [docs/JSON_EXAMPLES.md](docs/JSON_EXAMPLES.md) | [docs/DATABASE_SETUP.md](docs/DATABASE_SETUP.md)
- **AI Modules**: [docs/NLP_MODULE.md](docs/NLP_MODULE.md) | [docs/NLP_DATASETS.md](docs/NLP_DATASETS.md) | [docs/NLP_EVALUATION.md](docs/NLP_EVALUATION.md) | [docs/VISION_MODULE.md](docs/VISION_MODULE.md) | [docs/VIDEO_PROCESSING.md](docs/VIDEO_PROCESSING.md) | [docs/VISION_EVALUATION.md](docs/VISION_EVALUATION.md) | [docs/OCR_MODULE.md](docs/OCR_MODULE.md) | [docs/OCR_TESTING.md](docs/OCR_TESTING.md) | [docs/GEOLOCATION_MODULE.md](docs/GEOLOCATION_MODULE.md) | [docs/GEOCODING_POLICY.md](docs/GEOCODING_POLICY.md) | [docs/SCORE_FUSION.md](docs/SCORE_FUSION.md) | [docs/SCORING_METHODOLOGY.md](docs/SCORING_METHODOLOGY.md)
- **Quality & Performance Reports**: [docs/TEST_REPORT.md](docs/TEST_REPORT.md) | [docs/BUG_REPORT.md](docs/BUG_REPORT.md) | [docs/PERFORMANCE_REPORT.md](docs/PERFORMANCE_REPORT.md)

---

## License

This project is licensed under the [MIT License](LICENSE).
