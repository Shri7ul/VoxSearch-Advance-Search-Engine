# Real-caption indexing workflow: validate -> dry-run -> typed confirmation -> index.
# Reads the dev DB password at runtime from the git-ignored file; never prints it.
$ErrorActionPreference = 'Stop'

$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$manifest = Join-Path $root 'docs\dev\manifest.example.json'
if ($args.Count -gt 0) { $manifest = $args[0] }

$passwordFile = Join-Path $root 'infrastructure\docker\.env.dev-db'
if (-not (Test-Path $passwordFile)) { throw 'Missing infrastructure/docker/.env.dev-db' }
$line = Get-Content $passwordFile | Where-Object { $_ -match '^VOXSEARCH_DEV_DB_PASSWORD=' } | Select-Object -First 1
if (-not $line) { throw 'VOXSEARCH_DEV_DB_PASSWORD missing' }
$password = ($line -replace '^VOXSEARCH_DEV_DB_PASSWORD=', '').Trim()
$dbUrl = "postgresql+psycopg://voxsearch:$password@127.0.0.1:5432/voxsearch_dev"
Write-Output 'TARGET host=127.0.0.1 port=5432 db=voxsearch_dev'
if ($dbUrl -notmatch '@127\.0\.0\.1:5432/voxsearch_dev$') { throw 'REFUSED: not the local dev database' }
Write-Output 'HOST CHECK: localhost OK'

$env:DATABASE_URL = $dbUrl
$env:EMBEDDING_THREADS = '8'
if (-not $env:VOXSEARCH_EMBEDDING_PYTHON) {
    $env:VOXSEARCH_EMBEDDING_PYTHON = Join-Path $root 'backend\.venv-embedding\Scripts\python.exe'
}
if (-not $env:VOXSEARCH_EMBEDDING_MODEL_PATH) {
    throw 'Set VOXSEARCH_EMBEDDING_MODEL_PATH to the local bge-m3 snapshot before running this script.'
}
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

$backend = Join-Path $root 'backend'
$python = Join-Path $backend '.venv\Scripts\python.exe'
$cli = Join-Path $backend 'scripts\index_transcript.py'

Write-Output '--- validate-manifest ---'
& $python $cli validate-manifest --manifest $manifest
if ($LASTEXITCODE -ne 0) { throw 'validate-manifest failed' }
Write-Output '--- dry-run ---'
& $python $cli dry-run --manifest $manifest
if ($LASTEXITCODE -ne 0) { throw 'dry-run failed' }

$confirmation = Read-Host 'Type INDEX to write to voxsearch_dev'
if ($confirmation -ne 'INDEX') { Write-Output 'CANCELLED: no rows written'; return }

try {
    & $python $cli index-manifest --manifest $manifest
} finally {
    Write-Output 'Workflow finished; embedding worker closes with the CLI process.'
}
