# System Architecture Specification

## Implemented request path and proposed event pipeline

React and Axios call FastAPI routes under `/api/v1`. The analysis orchestrator dispatches
work to threads, shares media sampling between Vision and OCR, passes cleaned OCR into
NLP and location extraction, and writes typed results with SQLAlchemy repositories.
PostgreSQL is the production DB target. ELA media uses local filesystem paths. Standalone
verification retrieves passages, clusters them per request, and returns a cited result.
The workers package has no durable job runner. The design sections below describe earlier
requirements and should be read together with the [current audit](PROJECT_AUDIT.md).

For the pilot, retain the FastAPI monolith and start one separate worker backed by
PostgreSQL job leases. Persist source configuration, normalized reports and versions,
stable event IDs, event membership with versioned assignment, claim/evidence relations,
analyst decisions, and an alert outbox. Each stage should have explicit state, idempotent
keys, bounded retries and source-level backoff. Use measured corpus and query growth to
decide whether PostgreSQL full-text and vector indexing are sufficient. Keep inference
module interfaces and record the model plus configuration version with each output.

Browser and API authentication should establish workspace membership before any tenant data
query. A central repository policy scopes analysis rows, event state, uploads, artifacts,
evidence retrieval, and cache keys. Backfill ownership on a verified copy before enabling
legacy access. Use read-only public source data for public workflows where permissions permit.

## 1. Architectural Overview & Core Design Principles

The **Multimodal AI-Powered Fake News and Misinformation Detection System** is designed as a **Modular Monorepo** housing a **Modular Monolith FastAPI Backend**, an **Asynchronous Inference Worker**, **Domain-Isolated AI Packages**, a **Shared Contract Layer**, and a **React + Leaflet SPA**.

For a 4-person team delivering within 14 weeks, a modular monolith with an optional separated worker process provides clean module isolation without the operational overhead of distributed microservices, Kafka brokers, or gRPC meshes.

### Six Core Architectural Invariants

1. **Strict Separation of API Routes & Business Logic**: FastAPI routers handle only HTTP parsing, auth/rate-limiting, and status codes (`202` / `200`). All validation, caching, AI orchestration, and persistence live in `backend/app/services/`.
2. **Physical Separation of Inference & Training**: Production runtime (`ai/<domain>/inference/`) contains lightweight, stateless predictors with zero training dependencies (no `wandb`, `datasets`, or optimizer code). Model curation and training live exclusively in `ai/<domain>/training/`.
3. **Protocol-Based Dependency Injection**: `AnalysisOrchestrator` depends exclusively on `typing.Protocol` interfaces in `shared/interfaces/`, never on concrete PyTorch, PaddleOCR, or HuggingFace classes. FastAPI's composition root (`dependencies.py`) injects real or mock services at startup.
4. **Single-Source-of-Truth Data Contracts**: All inter-module payloads are strictly typed Pydantic v2 models in `shared/contracts/`, which auto-generate the OpenAPI v3 schema consumed by TypeScript on the frontend.
5. **Manifest-Driven Hot-Swappable Models**: Model weights and runtime formats (`onnx` vs. `pytorch`) are resolved from `model_artifacts/registry.yaml`. Upgrading from Week-6 baseline weights to Week-10 fine-tuned ONNX models requires zero backend or orchestrator code edits.
6. **Acyclic Dependency Graph (DAG)**: Sibling AI packages (`nlp`, `vision`, `ocr`, `geolocation`) never import one another, and lower layers never import `backend/`. Violations are blocked in CI via `import-linter`.

---

## 2. Complete Modular Monorepo Structure

The workspace root (`g:\My Drive\final fyp\`) represents the monorepo root `multimodal-misinformation-system/`:

```text
multimodal-misinformation-system/
├── pyproject.toml                       # Editable workspace install (shared, ai, backend) & lint rules
├── .gitignore                           # Ignores model binaries, raw datasets, .env, build outputs
├── .env.example                         # Template for DB URL, USE_MOCK_AI, storage & geocoder config
│
├── frontend/                            # [Member 4] React + TypeScript + Tailwind + Leaflet SPA
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── tests/                           # Vitest + React Testing Library unit/component specs
│   └── src/
│       ├── api/                         # Typed HTTP client & polling hooks generated/aligned with OpenAPI
│       ├── components/
│       │   ├── common/                  # Disclaimer banner, status badges, error states, layout shell
│       │   ├── upload/                  # MultimodalDropzone, modality selector, client-side validator
│       │   ├── report/                  # ExecutiveVerdictCard, NLPCredibilityPanel, MediaBiasGauge, ELASlider, FrameStrip
│       │   ├── map/                     # LeafletGeospatialMap, cluster layer, provenance legend
│       │   └── history/                 # HistoryTable, FilterBar, pagination controls
│       ├── hooks/                       # useAnalysisPolling, useHistoryQuery, useFileValidation
│       ├── mocks/                       # MSW handlers & deterministic JSON fixtures for offline UI dev
│       ├── pages/                       # AnalyzePage, ReportDetailPage, HistoryPage
│       ├── types/                       # TypeScript interfaces synced from shared OpenAPI schema
│       └── utils/                       # Formatters, risk-tier color helpers, export helpers
│
├── backend/                             # [Member 3] FastAPI Application, Orchestration & Persistence
│   └── app/
│       ├── main.py                      # FastAPI app factory, CORS, lifespan hooks, static mount
│       ├── core/
│       │   ├── config.py                # Pydantic Settings (env vars, file size/duration caps, timeouts)
│       │   ├── dependencies.py          # Composition Root (DI wiring for real/mock AI, DB, storage)
│       │   ├── security.py              # Magic-byte validation, ffprobe duration check, rate limiter
│       │   └── logging.py               # Structured JSON logging with correlation job_id
│       ├── api/
│       │   └── v1/
│       │       ├── router.py            # Aggregates v1 routers
│       │       ├── analyses.py          # Thin HTTP routes: POST /analyses, GET /analyses/{id}, export
│       │       ├── history.py           # Thin HTTP routes: GET /history, DELETE /analyses/{id}
│       │       └── health.py            # Liveness, readiness, and model registry version check
│       ├── services/
│       │   ├── analysis_orchestrator.py # Core multimodal pipeline coordinator (uses Protocols only)
│       │   ├── history_service.py       # Search, filtering, pagination, and deletion logic
│       │   ├── storage_service.py       # LocalVolumeStorage & S3CompatibleStorage implementations
│       │   └── geo_cache_adapter.py     # Implements GeocodingCacheProtocol backed by PostgreSQL
│       ├── workers/
│       │   └── task_runner.py           # Async background job runner & stage status updater
│       └── db/
│           ├── session.py               # Async/sync SQLAlchemy 2.0 engine & session factory
│           ├── models.py                # ORM models (AnalysisJob, MediaArtifact, ExtractedLocation, GeocodingCache)
│           ├── repositories/
│           │   ├── analysis_repo.py     # CRUD + SHA-256 deduplication queries
│           │   └── geo_cache_repo.py    # Fast normalized toponym cache lookup/upsert
│           └── migrations/              # Alembic migration scripts
│
├── ai/                                  # [Members 1 & 2] Domain AI Packages (Inference vs. Training)
│   ├── base/
│   │   ├── model_loader.py              # Reads model_artifacts/registry.yaml; singleton ONNX/PyTorch cache
│   │   └── preprocessing.py             # Shared text normalization & image tensor utilities
│   ├── nlp/                             # [Member 1] Fake-News Credibility & Media Bias
│   │   ├── inference/
│   │   │   ├── service.py               # Implements NLPServiceProtocol (+ <15 token guardrail)
│   │   │   ├── credibility_predictor.py # DeBERTa-v3 ONNX/PyTorch misinformation scorer + calibration
│   │   │   ├── bias_predictor.py        # 3-class ideological slant + loaded-language scorer
│   │   │   ├── explainer.py             # Top contributing sentence/span extractor
│   │   │   └── mock_service.py          # Deterministic mock for backend/frontend offline tests
│   │   └── training/                    # Isolated offline scripts (never imported by backend)
│   │       ├── configs/                 # Hyperparameters & dataset split YAML configs
│   │       ├── data_prep.py             # WELFake/FakeNewsNet/LIAR/BABE cleaner (strips dateline leaks)
│   │       ├── train_credibility.py
│   │       ├── train_bias.py
│   │       ├── calibrate.py             # Temperature scaling calibration
│   │       ├── evaluate.py              # Macro-F1, ROC-AUC, short-vs-long slice metrics
│   │       └── export_onnx.py           # Exports weights + checksums to model_artifacts/nlp/
│   ├── vision/                          # [Member 2] Visual Forensics, Tampering & Deepfake Detection
│   │   ├── inference/
│   │   │   ├── service.py               # Implements VisionServiceProtocol
│   │   │   ├── video_sampler.py         # Single-pass 1 fps keyframe extractor (max 30 frames)
│   │   │   ├── ela_analyzer.py          # Error Level Analysis residual heatmap PNG generator
│   │   │   ├── exif_inspector.py        # EXIF camera/software/GPS extractor
│   │   │   ├── face_detector.py         # MediaPipe / MTCNN face cropper
│   │   │   ├── deepfake_predictor.py    # Per-frame face deepfake classifier + top-k temporal pooling
│   │   │   ├── tamper_predictor.py      # Synthetic/spliced image classifier
│   │   │   └── mock_service.py
│   │   └── training/                    # Isolated offline training scripts
│   │       ├── configs/
│   │       ├── data_prep.py             # Video-ID-level FF++ c23 & Celeb-DF splits (no frame leakage)
│   │       ├── augmentations.py         # JPEG QF 50-90, resize, social compression transforms
│   │       ├── train_deepfake.py
│   │       ├── train_tamper.py
│   │       ├── evaluate.py
│   │       └── export_onnx.py
│   ├── ocr/                             # [Member 2] Scene, Meme, Screenshot & Video Frame OCR
│   │   ├── inference/
│   │   │   ├── service.py               # Implements OCRServiceProtocol
│   │   │   ├── paddle_engine.py         # PaddleOCR PP-OCRv4 wrapper with >= 0.65 confidence filter
│   │   │   ├── text_cleaner.py          # Regex social-UI chrome removal & whitespace normalization
│   │   │   ├── frame_deduplicator.py    # Cross-frame fuzzy deduplication (>= 0.85 similarity)
│   │   │   └── mock_service.py
│   │   └── evaluation/
│   │       └── evaluate_ocr.py          # CER/WER evaluation on labeled meme/screenshot fixtures
│   ├── geolocation/                     # [Member 1] Geoparsing, Disambiguation & Geocoding
│   │   ├── inference/
│   │   │   ├── service.py               # Implements GeolocationServiceProtocol
│   │   │   ├── ner_extractor.py         # spaCy GPE/LOC/FAC extractor tagging provenance
│   │   │   ├── disambiguator.py         # Context-aware & population-prior toponym resolution
│   │   │   ├── geocoder_chain.py        # Cache -> geonamescache -> throttled Nominatim chain
│   │   │   └── mock_service.py
│   │   └── evaluation/
│   │       └── evaluate_geoparser.py
│   └── fusion/                          # [Shared M1/M2/M3] Cross-Modal Check & Score Aggregation
│       ├── inference/
│       │   ├── service.py               # Implements FusionServiceProtocol
│       │   ├── clip_consistency.py      # Zero-shot CLIP image-text similarity scorer
│       │   ├── score_aggregator.py      # Weighted rule aggregator preserving partial-failure flags
│       │   └── mock_service.py
│       └── calibration/
│           └── tune_weights.py          # Threshold tuning on multimodal validation fixtures
│
├── shared/                              # [All Members] Zero-Dependency Contracts & Protocols
│   ├── constants.py                     # Caps (300s video, 50MB, 1fps, 15-token floor, risk tiers)
│   ├── exceptions.py                    # Typed domain exceptions (ValidationError, InferenceTimeout)
│   ├── contracts/                       # Pydantic v2 schemas (auto-exported to OpenAPI)
│   │   ├── common.py                    # ModuleStatus enum, RiskTier enum, ErrorDetail
│   │   ├── ingestion.py                 # AnalysisCreateRequest, JobStatusResponse
│   │   ├── ocr.py                       # OCRRegion, OCRResult
│   │   ├── vision.py                    # EXIFMetadata, FrameFlag, VisionResult
│   │   ├── nlp.py                       # CredibilityScore, BiasResult, EvidenceSpan, NLPResult
│   │   ├── geolocation.py               # LocationPin, GeoResult
│   │   └── fusion.py                    # CrossModalCheck, UnifiedAnalysisReport
│   └── interfaces/                      # typing.Protocol service contracts
│       ├── ocr_service.py
│       ├── vision_service.py
│       ├── nlp_service.py
│       ├── geo_service.py
│       ├── fusion_service.py
│       ├── geocoder.py                  # GeocodingCacheProtocol (breaks DB coupling for ai/geo)
│       └── storage.py                   # MediaStorageProtocol
│
├── datasets/                            # Gitignored large corpora + committed tiny CI fixtures
│   ├── raw/                             # (gitignored) Downloaded academic datasets
│   ├── processed/                       # (gitignored) Cleaned splits
│   └── fixtures/                        # (committed) 5-10 tiny sample text/image/video test fixtures
│
├── model_artifacts/                     # Model manifest (committed) + binary weights (gitignored)
│   ├── registry.yaml                    # Active model IDs, versions, formats (onnx/pt), SHA-256
│   ├── nlp/
│   ├── vision/
│   └── ocr/
│
├── tests/                               # Cross-cutting automated test suites
│   ├── unit/                            # Pure unit tests per AI & backend module
│   ├── contract/                        # Verifies Real*Service & Mock*Service match Pydantic schemas
│   ├── integration/                     # End-to-end FastAPI + Postgres + real/mock pipeline tests
│   └── e2e/                             # Playwright / full-stack smoke tests
│
├── docs/                                # Project specifications, architecture, ADRs, thesis drafts
├── scripts/                             # Dev setup, model download, OpenAPI export, demo seeding
├── docker/                              # Dockerfiles, Nginx config, Compose dev/prod manifests
└── .github/workflows/                   # CI pipelines for backend/AI, frontend, and OpenAPI drift check
```

---

## 3. Layered Dependency Rules & Circular-Dependency Prevention

Every Python import in the monorepo follows a strict **Directed Acyclic Graph (DAG)**. No lower layer may import a higher layer, and **no AI domain module may import a sibling AI domain module**.

```mermaid
flowchart TD
    FE["React + Leaflet SPA (frontend/src)"] -->|"Typed REST JSON via OpenAPI"| API["Layer 4: FastAPI Routes (backend/app/api)"]
    API -->|"Calls Service Interfaces"| SVC["Layer 3: Orchestrator & Backend Services (backend/app/services)"]
    SVC -->|"ORM Persistence"| DB["Layer 3: PostgreSQL Repositories (backend/app/db)"]
    SVC -->|"Invokes via Protocols"| FUS["Layer 2: Multimodal Fusion Inference (ai/fusion/inference)"]
    SVC -->|"Invokes via Protocols"| DOM["Layer 1: Domain AI Inference (nlp, vision, ocr, geolocation)"]
    FUS -->|"Uses ModelLoader"| BASE["Layer 1b: Shared AI Utilities (ai/base)"]
    DOM -->|"Uses ModelLoader"| BASE
    API -->|"Validates Schemas"| SHD["Layer 0: Shared Contracts & Protocols (shared/)"]
    SVC -->|"Depends on Contracts & Protocols"| SHD
    FUS -->|"Imports Contracts & Protocols"| SHD
    DOM -->|"Implements Protocols & Returns Contracts"| SHD
    TRN["Isolated Offline Training (ai/*/training)"] -.->|"Exports ONNX / Weights + Checksums"| ART["Model Artifacts Registry (model_artifacts/)"]
    BASE -.->|"Loads Active Checkpoints at Startup"| ART
```

### Allowed vs. Forbidden Imports Matrix

| Source Module | Allowed Imports | Explicitly Forbidden Imports |
| :--- | :--- | :--- |
| `shared/` | Python stdlib, `pydantic` | `backend.*`, `ai.*`, `torch`, `paddleocr`, `sqlalchemy` |
| `ai/base/` | `shared.*`, `onnxruntime`, `torch`, `pyyaml` | `backend.*`, `ai.<domain>.*` |
| `ai/<domain>/inference/` | `shared.*`, `ai/base/*`, domain ML libs | `backend.*`, `ai/<other_domain>.*`, `ai/*/training/*` |
| `ai/<domain>/training/` | `shared.*`, `datasets`, `timm`, `transformers` | `backend.*` (and never imported by runtime code) |
| `backend/app/db/` | `sqlalchemy`, `shared.contracts.*` | `backend.app.api.*`, `ai.*` |
| `backend/app/services/` | `shared.*`, `backend.app.db.*`, `backend.app.core.*` | `backend.app.api.*`, `ai/*/training/*` |
| `backend/app/api/` | `shared.contracts.*`, `backend.app.services.*`, `backend.app.core.dependencies` | `backend.app.db.models`, `ai.*` |
| `backend/app/core/dependencies.py` | Composition Root: wires `ai.*.inference` + `backend.app.services` | `ai/*/training/*` |

> **Why `GeocodingCacheProtocol` matters**: `ai/geolocation/inference/` needs to check the PostgreSQL geocoding cache without importing `backend/app/db/`. By defining `GeocodingCacheProtocol` in `shared/interfaces/geocoder.py` and injecting `PostgresGeoCacheAdapter` from `backend/app/services/geo_cache_adapter.py`, `ai/geolocation` stays 100% database-agnostic and unit-testable in memory.

---

## 4. Service Interfaces, Dependency Injection & Model Replacement

### 4.1 Protocol-Driven Orchestration

`shared/interfaces/` defines crisp Python `Protocol` contracts for every AI capability:
- `OCRServiceProtocol.extract(media_input) -> OCRResult`
- `VisionServiceProtocol.analyze(media_input, shared_frames) -> VisionResult`
- `NLPServiceProtocol.analyze(text_payload) -> NLPResult`
- `GeolocationServiceProtocol.resolve(geo_input, cache_adapter) -> GeoResult`
- `FusionServiceProtocol.fuse(ocr, vision, nlp, geo, media_frame) -> UnifiedAnalysisReport`

### 4.2 Composition Root & Mock Toggle

`backend/app/core/dependencies.py` acts as the single composition root:
- When `USE_MOCK_AI=true`, FastAPI injects `MockOCRService`, `MockVisionService`, `MockNLPService`, `MockGeoService`, and `MockFusionService`. Backend API tests, database migrations, and Frontend UI development run in `< 100ms` with zero GPU or ML weights.
- When `USE_MOCK_AI=false`, FastAPI resolves singleton real inference instances initialized via `ai/base/model_loader.py`.

### 4.3 Hot-Swappable Model Registry (`model_artifacts/registry.yaml`)

Each AI predictor reads its model path, runtime backend (`onnx` or `pytorch`), input resolution/max tokens, and SHA-256 checksum from `model_artifacts/registry.yaml`. Moving from Week-6 pretrained checkpoints to Week-10 fine-tuned models only requires dropping the `.onnx` file into `model_artifacts/` and updating one YAML entry—no changes to FastAPI routes, orchestrator logic, or frontend code.

---

## 5. Independent Development & Testing Strategy

| Team Stream | Independent Workspace | Test Isolation Mechanism | Sync / Contract Check |
| :--- | :--- | :--- | :--- |
| **Member 1 (NLP & Geo)** | `ai/nlp/`, `ai/geolocation/` | Runs `pytest` against `datasets/fixtures/` and an in-memory dict implementing `GeocodingCacheProtocol` | Contract tests verify `NLPResult` & `GeoResult` Pydantic compliance |
| **Member 2 (CV & OCR)** | `ai/vision/`, `ai/ocr/` | Runs `pytest` against sample meme/screenshot/MP4 fixtures with zero DB or FastAPI dependency | Contract tests verify `VisionResult`, `OCRResult`, and PNG ELA output |
| **Member 3 (Backend & Cloud)** | `backend/`, `docker/`, `.github/` | Runs API + DB integration tests using `USE_MOCK_AI=true` + ephemeral Postgres container | CI runs `import-linter` + OpenAPI schema export check |
| **Member 4 (Frontend & Docs)** | `frontend/`, `docs/` | Develops UI components against MSW mocks + auto-generated TypeScript types from `openapi.json` | CI checks frontend types against exported backend OpenAPI schema |

---

## 6. Local Development vs. Cloud Deployment Topologies

The exact same application code supports lightweight local laptops and production cloud servers via environment configuration and Docker Compose profiles:

```mermaid
flowchart LR
    subgraph LocalDev["Local Development Topology (Laptop / Workstation)"]
        L_FE["Vite Dev Server (localhost:5173)"] -->|"Proxy /api"| L_BE["FastAPI + In-Process Worker (USE_MOCK_AI or Local ONNX)"]
        L_BE --> L_DB["Docker PostgreSQL 16"]
        L_BE --> L_FS["Local Disk Media Volume"]
    end

    subgraph CloudProd["Cloud Deployment Topology (Staging / Production)"]
        C_FE["Nginx / CDN Static React Bundle"] -->|"HTTPS /api/v1"| C_API["FastAPI API Container (Read-Only Routes + Enqueue)"]
        C_API --> C_DB["Managed PostgreSQL 16"]
        C_API --> C_S3["Shared Media Volume / S3 Storage"]
        C_WRK["Dedicated Inference Worker Container (Same Image, ONNX Runtime)"] -->|"Polls / Executes Jobs"| C_DB
        C_WRK --> C_S3
        C_WRK -->|"Reads"| C_ART["Read-Only Model Artifacts Volume"]
    end
```

- **Local Development**: Member 4 runs `frontend/` with Vite hot-reload (`USE_MOCK_AI=true` in Docker backend or MSW in browser). Members 1–3 run `docker/docker-compose.dev.yml` with local volumes mounted for instant reload.
- **Cloud Production**: `docker/docker-compose.prod.yml` splits the stateless `api` container (fast HTTP response, low RAM) from the `worker` container (singleton ONNX models loaded in `4–8 GB` RAM) built from the exact same `backend.Dockerfile`, ensuring API responsiveness never degrades during heavy 300s video inference.
