# Run the real search stack locally (M4)

Ports: PostgreSQL `127.0.0.1:5432`, API `127.0.0.1:8000`, frontend `http://localhost:3000`.

## Database

```powershell
$docker = 'C:\Program Files\Docker\Docker\resources\bin\docker.exe'
& $docker ps --filter name=voxsearch-dev-db --format '{{.Names}} {{.Status}}'
& $docker stop voxsearch-dev-db      # failure test
& $docker start voxsearch-dev-db     # wait for healthy before searching again
```

The dev password lives in `infrastructure/docker/.env.dev-db` (git-ignored).
Do not print it.

## API

From the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\dev\run_api.ps1
```

The script reads the password at runtime, builds `DATABASE_URL` for
`voxsearch_dev` in memory, prints only host/port/db, refuses non-local hosts,
and starts **one** uvicorn worker with no `--reload`.

Session env set by the script (defaults for the MVP):

| Variable | Value |
|---|---|
| `EMBEDDING_WORKER_MODE` | `persistent` |
| `EMBEDDING_THREADS` | `4` (API; bulk indexing used `8`) |
| `EMBEDDING_WARMUP_ON_STARTUP` | `true` |
| `CORS_ALLOW_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` |
| `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` | `1` |

**Never** add `--reload` or `--workers N`: each API worker creates its own
~1.8 GB BGE-M3 model process. Warm-up loads the model during startup, so the
first search after readiness is already warm (~0.2–0.5 s). On 2026-11-30 the
API was healthy 8.8 s after launch on the local AMD Ryzen 9 9900X.

Stop the API by killing the whole tree (replace `<PID>` with the wrapper PID):

```powershell
taskkill /PID <PID> /T /F
```

Confirm no orphans:

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -match 'uvicorn app\.main:app|embedding_worker\.(server|worker)' }
```

The result must be empty.

## Frontend

```powershell
cd frontend
$env:NEXT_PUBLIC_API_BASE_URL='http://localhost:8000'
npm run dev          # http://localhost:3000
```

No real `.env.local` is committed. For a production check use
`npm run build` then `npm run start` instead of `npm run dev`.

## Indexed demo data

The seven `DEMO*` videos are synthetic. Rebuild them from `backend/`:

```powershell
$env:DATABASE_URL='postgresql+psycopg://<user>:<password>@127.0.0.1:5432/voxsearch_dev'
python scripts\index_transcript.py wipe-demo --yes
python scripts\index_transcript.py index-manifest --manifest scripts\demo_data\manifest.json
```

Use `EMBEDDING_THREADS=8` for bulk indexing; use `4` for the API.
See `INDEXING_LOCAL.md` for manifest format and verification queries.

## Failure modes observed

- Bad requests return `422` JSON with a `detail` field.
- Database outage returns `503 {"detail":"Search is temporarily unavailable."}`;
  no connection string, password or stack trace is sent to the client.
- Killing the embedding worker causes one recovery request (~10 s reload), then
  requests return to ~0.2 s.
