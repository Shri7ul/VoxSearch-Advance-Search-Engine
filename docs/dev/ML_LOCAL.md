# Local ML verification (M2)

Real BGE-M3 inference runs **only** in the isolated
`backend/.venv-embedding` interpreter. The core API venv never imports torch.
Everything is offline: the weights come from the local Hugging Face cache and
no download/install is performed.

Date of measurements: **2026-11-30**.

## Hardware / software used

- CPU: AMD Ryzen 9 9900X, 12 physical / 24 logical cores
- RAM: 15.06 GiB
- OS: Windows 11 Pro
- Python: 3.12.10 (both venvs)
- torch: 2.9.1+cpu (`torch.get_num_threads()` = 12 in the embedding venv)
- transformers: 4.57.6
- FlagEmbedding: 1.4.2
- sentence-transformers: 5.2.0

## Model path

The cache entry is:

```text
C:\Users\USER\.cache\huggingface\hub\models--BAAI--bge-m3
```

`refs/main` points at snapshot:

```text
5617a9f61b028005a4858fdac845db406aefb181
```

Set `VOXSEARCH_EMBEDDING_MODEL_PATH` to the snapshot directory, not the repo
root:

```text
C:\Users\USER\.cache\huggingface\hub\models--BAAI--bge-m3\snapshots\5617a9f61b028005a4858fdac845db406aefb181
```

That snapshot contains `pytorch_model.bin`, `config.json`, `tokenizer.json`,
`tokenizer_config.json`, `special_tokens_map.json`, `sentencepiece.bpe.model`,
`modules.json`, `config_sentence_transformers.json`,
`sentence_bert_config.json`, `1_Pooling/config.json` and `README.md`.

## PowerShell setup (session only)

```powershell
$env:VOXSEARCH_LIVE_EMBEDDING='1'
$env:VOXSEARCH_EMBEDDING_PYTHON='<repo>\backend\.venv-embedding\Scripts\python.exe'
$env:VOXSEARCH_EMBEDDING_MODEL_PATH='<HF cache>\models--BAAI--bge-m3\snapshots\<snapshot-hash>'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
# Optional in the parent shell; the worker client forces OMP_NUM_THREADS=4.
$env:OMP_NUM_THREADS='4'
```

The worker client always forces `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
`TOKENIZERS_PARALLELISM=false` and `OMP_NUM_THREADS=4` inside the subprocess.
It never forwards `DATABASE_URL` or any `*_KEY`/`*_TOKEN`/`*_SECRET` variable.

## Live tests

```powershell
cd <repo>\backend
.\.venv\Scripts\python.exe -m pytest -q -m live_embedding
.\.venv\Scripts\python.exe -m pytest -q -s tests/test_embedding_live_quality.py
```

For the pgvector round-trip, also point at the disposable local database:

```powershell
$pw = ((Get-Content ..\infrastructure\docker\.env.dev-db |
    Where-Object { $_ -match '^VOXSEARCH_DEV_DB_PASSWORD=' }) -replace '^VOXSEARCH_DEV_DB_PASSWORD=','').Trim()
$env:VOXSEARCH_LIVE_PGVECTOR='1'
$env:VOXSEARCH_TEST_DATABASE_URL="postgresql+psycopg://voxsearch:$pw@127.0.0.1:5432/voxsearch_test"
Write-Output 'TARGET host=127.0.0.1 port=5432 db=voxsearch_test'
.\.venv\Scripts\python.exe -m pytest -q -s tests/test_embedding_roundtrip_live.py
```

Never print the password. Stop if the printed host is not `127.0.0.1` or
`localhost`.

## Benchmark

```powershell
.\.venv\Scripts\python.exe scripts\bench_embedding.py
```

The script reads only `VOXSEARCH_EMBEDDING_PYTHON` and
`VOXSEARCH_EMBEDDING_MODEL_PATH` from the environment and prints only labelled
numbers.

### Measured results (2026-11-30)

| Measurement | Value |
|---|---:|
| Cold start to first vector (incl. model load) | 6.246 s |
| Warm single-text latency, median (30 runs) | 6.176 s |
| Warm single-text latency, p95 (30 runs) | 6.226 s |
| Batch 1: seconds / texts per second | 6.670 s / 0.150 |
| Batch 8: seconds / texts per second | 11.486 s / 0.696 |
| Batch 32: seconds / texts per second | 28.046 s / 1.141 |
| Worker process-tree peak RSS | 1,975,701,504 bytes (≈1.84 GiB) |
| `torch.get_num_threads()` | 12 |
| `OMP_NUM_THREADS` in parent | unset (worker forces 4) |

### End-to-end `QueryEmbeddingService`

| Call | Seconds |
|---|---:|
| call 1 (cold) | 6.127 s |
| calls 2–5 | 6.244, 6.172, 6.249, 6.126 |
| median of calls 2–5 | 6.208 s |

Each call launches a **new** worker subprocess and reloads the model; there is
no persistent worker. `QueryEmbeddingService` therefore pays roughly the cold
start on every `/search` query with the current design.
