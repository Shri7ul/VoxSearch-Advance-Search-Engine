# Start the real FastAPI app against the local disposable dev database.
# Password is read at runtime from the git-ignored file and never printed.
$ErrorActionPreference = 'Stop'

$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$passwordFile = Join-Path $root 'infrastructure\docker\.env.dev-db'
if (-not (Test-Path $passwordFile)) {
    throw 'Missing infrastructure/docker/.env.dev-db'
}
$line = Get-Content $passwordFile | Where-Object { $_ -match '^VOXSEARCH_DEV_DB_PASSWORD=' } | Select-Object -First 1
if (-not $line) {
    throw 'VOXSEARCH_DEV_DB_PASSWORD is missing from the local credential file'
}
$password = ($line -replace '^VOXSEARCH_DEV_DB_PASSWORD=', '').Trim()
if ($password.Length -lt 8) {
    throw 'Local dev DB password is unusable'
}

$dbUrl = "postgresql+psycopg://voxsearch:$password@127.0.0.1:5432/voxsearch_dev"
Write-Output 'TARGET host=127.0.0.1 port=5432 db=voxsearch_dev'
if ($dbUrl -notmatch '@127\.0\.0\.1:5432/voxsearch_dev$') {
    throw 'REFUSED: database host is not the local dev database'
}
Write-Output 'HOST CHECK: localhost OK'

$env:DATABASE_URL = $dbUrl
$env:VOXSEARCH_EMBEDDING_PYTHON = Join-Path $root 'backend\.venv-embedding\Scripts\python.exe'
$env:VOXSEARCH_EMBEDDING_MODEL_PATH = 'C:\Users\USER\.cache\huggingface\hub\models--BAAI--bge-m3\snapshots\5617a9f61b028005a4858fdac845db406aefb181'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:EMBEDDING_WORKER_MODE = 'persistent'
$env:EMBEDDING_THREADS = '4'
$env:EMBEDDING_WARMUP_ON_STARTUP = 'true'
$env:CORS_ALLOW_ORIGINS = 'http://localhost:3000,http://127.0.0.1:3000'

Set-Location (Join-Path $root 'backend')
Write-Output 'Starting uvicorn app.main:app on 127.0.0.1:8000 (single worker, no --reload)'
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
