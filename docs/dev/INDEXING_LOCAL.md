# Local transcript indexing (M3)

The reusable entry point is
`backend/app/services/transcript_indexing_pipeline.py::index_transcript`.
It reuses ingestion, sentence conversion, chunking, embedding and chunk
persistence, and owns ONE database transaction per video. The CLI in
`backend/scripts/index_transcript.py` is a thin wrapper; M6 will call the same
function directly.

Only **WebVTT** files are supported by the existing caption parser
(`app.youtube.transcript_adapter.parse_vtt`). SRT, JSON3 and plain text are not
supported. Every produced chunk is capped at 110 words by the pipeline
(chunker target 60–100 words); the worker still enforces its exact 256-token
limit and rejects anything longer with `text_too_long`.

## Environment (PowerShell, session only)

```powershell
$env:DATABASE_URL = 'postgresql+psycopg://<user>:<password>@127.0.0.1:5432/voxsearch_dev'
$env:VOXSEARCH_EMBEDDING_PYTHON = '<repo>\backend\.venv-embedding\Scripts\python.exe'
$env:VOXSEARCH_EMBEDDING_MODEL_PATH = '<HF cache>\models--BAAI--bge-m3\snapshots\<snapshot-hash>'
$env:EMBEDDING_THREADS = '8'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'   # for Bengali chunk text in smoke output
```

`DATABASE_URL` is read from the process environment only — the CLI never reads
`.env`. It prints only `host`, `port` and `db`, and refuses any host other than
`127.0.0.1` or `localhost`. Do not paste real credentials into docs or scripts.

## Commands

Run from `backend/`:

```powershell
# Clean previous demo rows (requires --yes after printing counts)
python scripts\index_transcript.py wipe-demo --yes

# One transcript
python scripts\index_transcript.py index --file scripts\demo_data\DEMOvid0001.vtt `
  --video-id DEMOvid0001 --title 'DEMO: Backpropagation' `
  --channel-id DEMOchan001 --channel-title 'Synthetic Demo Lecture Channel' `
  --duration-seconds 331 --language en --rights creator_permission

# All seven bundled synthetic transcripts
python scripts\index_transcript.py index-manifest --manifest scripts\demo_data\manifest.json

# Row counts and per-video chunk time bounds (numbers only)
python scripts\index_transcript.py stats

# Read-only retrieval smoke test through the service layer (not the HTTP API)
python scripts\search_smoke.py
```

Re-running `index-manifest` with unchanged files reports `status=unchanged`,
`embedded=0`, `skipped=<chunks>` and creates no new rows. Changing a cue creates
a new transcript asset, replaces the chunk rows for that video/model and deletes
stale chunks from the previous asset.

## Your own transcripts

1. Put WebVTT files under `backend/data/transcripts/` (the `data/` path is
   git-ignored; nothing under it is ever committed).
2. Create a JSON manifest that is a list of entries with `file`, `video_id`
   (11 characters), `title`, `channel_id`, `channel_title`, `duration_seconds`,
   `language`, and a `rights` object such as
   `{"authorization_type":"creator_permission","authorization_reference":"synthetic-demo-original-text"}`.
3. Run `index-manifest`. A bad entry is reported and skipped; the remaining
   entries still run.
4. Remove only `DEMO*` videos with `wipe-demo --yes`.

Rights are fail-closed: `creator_permission` / `explicit_license` with
`status=active`, a non-future `granted_at`, and no revocation or expiry. The
bundled demo text is original synthetic content, so `creator_permission` is the
truthful value.

## Measured on 2026-11-30

Hardware: AMD Ryzen 9 9900X, 12 physical / 24 logical cores, 15.06 GiB RAM,
Windows 11 Pro. Python 3.12.10, torch 2.9.1+cpu, FlagEmbedding 1.4.2,
BGE-M3 snapshot `5617a9f61b028005a4858fdac845db406aefb181`, `EMBEDDING_THREADS=8`.

| Video | Segments | Chunks | Embed s | Total s | Chunks/embed-s |
|---|---:|---:|---:|---:|---:|
| DEMOvid0001 | 53 | 10 | 8.497 | 8.634 | 1.177 |
| DEMOvid0002 | 54 | 11 | 2.795 | 2.890 | 3.936 |
| DEMOvid0003 | 59 | 10 | 3.062 | 3.159 | 3.266 |
| DEMOvid0004 | 57 | 11 | 3.055 | 3.156 | 3.601 |
| DEMOvid0005 | 57 | 11 | 2.731 | 2.827 | 4.028 |
| DEMOvid0006 | 62 | 11 | 2.664 | 2.772 | 4.129 |
| DEMOvid0007 | 27 | 4 | 1.303 | 1.458 | 3.070 |

Totals: 369 segments, 68 chunks, 24.107 s embed time, 24.896 s total.
The first cold worker start dominates DEMOvid0001; later queries are ~0.16–0.20 s.
