# Local disposable PostgreSQL + pgvector (M1)

This is a **local, disposable** development database. It is not for production
or any shared environment. The password lives only in the git-ignored
`infrastructure/docker/.env.dev-db` file and is never printed.

All commands below assume PowerShell from the repository root unless stated.
Docker must already be installed and running.

## Generate the local password (once)

```powershell
$alphabet = @(48..57) + @(65..90) + @(97..122)
$password = -join ($alphabet | Get-Random -Count 32 | ForEach-Object { [char]$_ })
"VOXSEARCH_DEV_DB_PASSWORD=$password" | Set-Content -NoNewline infrastructure/docker/.env.dev-db
```

`infrastructure/docker/.env.dev-db` is git-ignored. Do not commit it and do not
print its contents.

## Start

```powershell
cd infrastructure/docker
docker compose --env-file .env.dev-db -f docker-compose.dev-db.yml up -d
docker compose --env-file .env.dev-db -f docker-compose.dev-db.yml ps
```

Expected: one service `db` from `pgvector/pgvector:pg16`, bound only to
`127.0.0.1:5432`, status `healthy`. The init SQL creates the `vector`
extension in both `voxsearch_dev` and `voxsearch_test`.

## Stop

```powershell
cd infrastructure/docker
docker compose --env-file .env.dev-db -f docker-compose.dev-db.yml down
```

## Reset (delete the named volume and all local data)

```powershell
cd infrastructure/docker
docker compose --env-file .env.dev-db -f docker-compose.dev-db.yml down -v
```

## Apply migrations (from `backend/`)

Set the URL for the current PowerShell session only. Never write it into a
tracked file. Always print only host, port and database before running Alembic.

```powershell
# From the repository root, read the ignored password file without printing it.
$pw = ((Get-Content infrastructure/docker/.env.dev-db |
    Where-Object { $_ -match '^VOXSEARCH_DEV_DB_PASSWORD=' }) -replace '^VOXSEARCH_DEV_DB_PASSWORD=','').Trim()

$env:DATABASE_URL = "postgresql+psycopg://voxsearch:$pw@127.0.0.1:5432/voxsearch_dev"
Write-Output 'TARGET host=127.0.0.1 port=5432 db=voxsearch_dev'

cd backend
python -m alembic current
python -m alembic upgrade head
python -m alembic heads
```

To target the disposable test database instead, replace `voxsearch_dev` with
`voxsearch_test` in the URL and in the printed host check.

## Run opt-in live pgvector tests

```powershell
$pw = ((Get-Content infrastructure/docker/.env.dev-db |
    Where-Object { $_ -match '^VOXSEARCH_DEV_DB_PASSWORD=' }) -replace '^VOXSEARCH_DEV_DB_PASSWORD=','').Trim()

$env:VOXSEARCH_TEST_DATABASE_URL = "postgresql+psycopg://voxsearch:$pw@127.0.0.1:5432/voxsearch_test"
$env:VOXSEARCH_LIVE_PGVECTOR = '1'
Write-Output 'TARGET host=127.0.0.1 port=5432 db=voxsearch_test'

cd backend
python -m pytest -q -m live_pgvector
```

The live tests create their own parent rows and roll back every transaction, so
the test database is left unchanged. They never read `.env` and never print the
URL or any credential.
