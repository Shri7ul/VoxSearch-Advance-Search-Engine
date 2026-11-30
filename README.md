# VoxSearch

A YouTube-first semantic video search engine that retrieves **spoken-content segments** and returns **timestamped video links**. Instead of matching only video titles or descriptions, VoxSearch is designed to search inside what was actually said in a video and link directly to the moment in the video where a matching phrase occurs.

> **Status (verified 2026-11-30):** The backend, schema/migrations, transcript pipeline, embedding and reranker contracts, workers, evaluation tooling, and a Next.js UI exist and pass their offline test suites. **The public search endpoint (`POST /api/v1/search`) is dense-vector only.** Hybrid retrieval, RRF fusion, deduplication, reranking, and context expansion exist as library services but are **not wired into the HTTP route**. Indexing is implemented as composable services but is **not registered as a runnable worker job**. Nothing has been run against live PostgreSQL/pgvector, Redis, Celery, Google OAuth/YouTube, or real model weights; the Phase 1 release gate is **BLOCKED**. See `docs/PROJECT_CONTEXT.md` and `docs/release/`.

---

## Project description

VoxSearch is intended to be a search engine over the *transcripts* of YouTube videos. A user types a natural-language query, and the system returns the most semantically relevant short transcript segments together with a deep link to the exact timestamp in the source video (e.g. `https://www.youtube.com/watch?v=VIDEO_ID&t=SECONDS`).

The project is organized as a monorepo so that the web frontend, API backend, machine-learning components, background workers, database schema, and deployment infrastructure can evolve together in a single version-controlled codebase.

---

## Core objective

Enable **semantic, timestamp-accurate retrieval of spoken content** from YouTube videos:

1. Ingest authorized video transcripts while preserving word/segment timings.
2. Turn transcript segments into dense vector embeddings.
3. Retrieve candidate segments for a query using hybrid (dense + lexical) search.
4. Re-rank candidates for relevance.
5. Return results as timestamped, deep-linked video segments.

The emphasis is on **finding the right moment inside a video**, not merely the right video.

---

## Main features

- **Semantic search over spoken content** — query by meaning, not just keywords.
- **Timestamped YouTube deep links** — jump straight to the relevant moment.
- **Hybrid retrieval** — combine dense vector search with full-text/lexical matching and fuse rankings.
- **Reranking** — a cross-encoder reranker to improve result ordering.
- **Transcript processing pipeline** — normalization, sentence segmentation, chunking, and timestamp preservation.
- **Background ingestion & indexing** — queue-driven workers so indexing runs without manual steps.
- **YouTube integration** — video discovery, channel registry, and authorized transcript sources.
- **Evaluation tooling** — retrieval metrics (Recall@10, MRR, nDCG), timestamp accuracy, and latency benchmarks.
- **Search frontend** — a web UI with result cards, timestamp links, and basic filters.

> All 50 goals have code-level acceptances recorded in `progress.md`; that is not live verification. The transcript processing pipeline (normalization, sentence segmentation, chunking, timestamp preservation) is implemented (Goals 09–13).

---

## Planned technology stack

> The stack below describes the target architecture. Core backend dependencies are pinned in `backend/requirements.txt`; optional ML and worker dependencies are isolated in their own requirement files (see `backend/README.md`).

| Layer | Planned technology |
| --- | --- |
| Frontend | Next.js (React, TypeScript) |
| Backend API | FastAPI (Python) |
| Database | PostgreSQL (via Supabase) with `pgvector` for embeddings |
| Auth / data platform | Supabase (URL + anon/service-role keys) |
| Caching / queue | Redis, Celery workers |
| Embeddings | `BGE-M3` (configurable via `EMBEDDING_MODEL`) |
| Reranker | BGE reranker (configurable via `RERANKER_MODEL`) |
| Transcript source | YouTube Data API (`YOUTUBE_API_KEY`) |
| Containerization / local dev | Docker, Docker Compose |
| Monitoring | Logs and metrics (to be defined) |

Backend Python dependencies are pinned and installed in the standalone `backend/.venv` (Python 3.12.10), and the relational schema exists as SQLAlchemy models plus Alembic migrations. No live Supabase/PostgreSQL project, Redis, ML model, or production service is configured, and no production database has been migrated.

---

## High-level architecture

```
                  ┌──────────────┐
   user query ──► │   frontend   │  (Next.js search UI)
                  └──────┬───────┘
                         │ HTTP
                  ┌──────▼───────┐
                  │   backend    │  (FastAPI /search endpoint)
                  └──────┬───────┘
                         │
        ┌────────────────┼─────────────────┐
        │                │                 │
  ┌─────▼─────┐   ┌──────▼──────┐   ┌──────▼──────┐
  │ embeddings│   │  retrieval  │   │  reranker   │
  │  (ML)     │   │  (hybrid)   │   │   (ML)      │
  └─────┬─────┘   └──────┬──────┘   └──────┬──────┘
        │                │                 │
        └────────────────┼─────────────────┘
                         │
                  ┌──────▼───────┐
                  │   database   │  Postgres + pgvector (Supabase)
                  └──────▲───────┘
                         │
        ┌────────────────┴─────────────────┐
        │            workers               │  discovery → ingestion → indexing
        │   (Redis queue + Celery)         │  (+ compliance)
        └────────────────▲─────────────────┘
                         │
                  ┌──────┴───────┐
                  │ YouTube API  │  authorized transcript sources
                  └──────────────┘
```

Flow: authorized transcripts are discovered and ingested by background workers, chunked with preserved timestamps, embedded, and indexed into the vector database. At query time the backend embeds the query, retrieves candidates via hybrid search, reranks them, and returns timestamped segments to the frontend.

The pieces exist at the code level (Goals 17–42 and 49), but the HTTP route currently uses only dense retrieval; hybrid ranking, reranking, and worker registration are not wired end to end. Live execution against real services is **not verified**; see `progress.md` and `docs/release/`.

---

## Repository structure

```
voxsearch/
├── frontend/            # Next.js web application (real; npm test/typecheck/build pass)
├── backend/             # FastAPI service, workers, migrations, and tests (real)
├── ml/                  # placeholders only (.gitkeep); ML code lives in backend/
├── workers/             # placeholders only; worker code lives in backend/app/workers/
├── database/            # placeholders only; migrations live in backend/migrations/
├── infrastructure/
│   ├── docker/          # Dockerfiles / compose artifacts (not built here)
│   └── monitoring/      # placeholder
├── docs/                # project context and release documentation
├── tests/               # placeholder only; tests live in backend/tests/ and frontend/tests/
├── .gitignore           # VCS exclusions
├── .env.example         # pointer to backend/.env.example
└── README.md            # This file
```

Empty directories are kept in version control using `.gitkeep` placeholder files.

---

## Development roadmap

The roadmap is tracked in phases; the canonical numbered Goal tracker is `progress.md`. Goals 12, 13 and 14 are ACCEPTED (Goal 14 is committed and pushed at `969c5b5`); Goal 15 (dense BGE-M3 embedding generation) is ACCEPTED; Goal 16 (vector database persistence) is ACCEPTED (live PostgreSQL verification pending).

| Phase | Goals | Focus | Status |
| --- | --- | --- | --- |
| Phase 1 — Project Foundation | 01–04 | Repo init, FastAPI setup, Next.js setup, Docker | **01–02 verified; 03–04 code/artifacts present (Docker not built)** |
| Phase 2 — Database Foundation | 05–08 | PostgreSQL, pgvector, video & transcript tables | **05, 07, 08 implemented; 06 code present; live pgvector not verified** |
| Phase 3 — Transcript Processing | 09–13 | Normalization, segmentation, timestamps, chunking | **09–11 implemented; 12–13 ACCEPTED** |
| Phase 4 — Embedding Engine | 14–17 | BGE-M3, vector insert, cosine search | **14–17 ACCEPTED** |
| Phase 5 — Semantic Search API | 18–21 | `/search` endpoint, query embedding, response schema | **18–21 ACCEPTED** |
| Phase 6 — Hybrid Search | 22–25 | PostgreSQL FTS, dense + lexical, RRF, dedup | **22–25 ACCEPTED** |
| Phase 7 — Reranking Engine | 26–28 | BGE reranker, candidate reranking, context | **26–28 ACCEPTED** |
| Phase 8 — Search Frontend | 29–33 | Search UI, API integration, result cards, links | **29–33 ACCEPTED** |
| Phase 9 — YouTube Integration | 34–38 | YouTube API, discovery, channel registry, auth | **34–38 ACCEPTED** |
| Phase 10 — Background Processing | 39–42 | Redis, Celery, retries, indexing automation | **39–42 ACCEPTED** |
| Phase 11 — Evaluation & Optimization | 43–46 | Test queries, Recall/MRR/nDCG, timestamp MAE, P95 | **43–46 ACCEPTED** |
| Phase 12 — Production Deployment | 47–50 | Production Docker, monitoring, backup/security, launch | **47–50 ACCEPTED** |

> Roadmap detail lives in `progress.md`. This README summarizes it for orientation.
>
> **Reading the statuses:** "ACCEPTED" means code/test-level acceptance in `progress.md`, not live verification.

---

## Current development status

**Current verified state:** `main` contains the backend, the `voxsearch` schema with six Alembic revisions (head `d1f4a7b9c2e5`, not applied to a live database), the transcript pipeline, embedding/reranker contracts, workers, evaluation tooling, and the Next.js UI. The backend offline suite and the frontend unit suite pass; `npm run typecheck` and `npm run build` pass after the M0 fix. The search endpoint is dense-vector only; hybrid/RRF/dedup/rerank are services, not route wiring; indexing is not registered as a worker job. No live PostgreSQL/pgvector, Redis, Celery, Google OAuth, or real model inference has been verified. `progress.md` is the canonical 50-goal tracker; its ACCEPTED entries are code-level, not live acceptance.

The section below is the **historical Goal 01 (Repository Initialization) record**, retained for traceability; it describes the initial scaffolding commit, not the current state.

### Historical — Goal 01 — Repository Initialization ✅

Completed in that change:

- Monorepo directory structure with placeholder files.
- `README.md` with project overview and roadmap.
- `.gitignore` covering Python, Node/Next.js, secrets, ML artifacts, datasets, and local dev artifacts.
- `.env.example` with placeholder variables only.

Intentionally out of scope for Goal 01 (since addressed in later goals, to the extent described above):

- No backend, frontend, database tables, or Supabase configuration.
- No ML models, workers, or API endpoints implemented.
- No packages installed.
- See `.env.example` for the configuration variables that will be needed later; copy it to `.env` and fill in real values only in a local, untracked environment.

Later goals cover the remaining roadmap phases (see `progress.md`).
