# Search pipeline (M5a)

## Modes and defaults

- `mode`: `"dense"` (default) or `"hybrid"`. The default stays dense because the
  synthetic eval showed hybrid was not better (see below).
- `group_by`: `"none"` (default, old flat shape) or `"video"` (additive grouped
  response in `groups`).
- `max_moments_per_video`: 1–5, default 3.
- `min_dense_score`: 0–1, default null (no cutoff). No cutoff is chosen by data
  yet: positive top scores were 0.5036–0.7265 (median 0.5867), negative top
  scores 0.3287 and 0.3855.

## Legs

1. Dense: query → persistent BGE-M3 worker → `VideoChunkSearchService`. The
   vector query uses an HNSW-eligible inner subquery
   (`ORDER BY embedding <=> :q LIMIT :candidates`) and an outer query for
   deterministic tie-breaks and joins.
2. Lexical (hybrid only): `to_tsvector('english', text) @@ to_tsquery(<OR of
   lexemes>)` built server-side from a bound parameter. Uses the same expression
   as the GIN index and `ts_rank_cd`. Queries with no lexemes produce no
   lexical candidates. SQL metacharacters remain bind parameters.
3. Fusion: accepted RRF (k=60) + dedup at chunk level. Every surviving chunk is
   re-scored with the true dense cosine. `score` still means cosine similarity;
   `dense_score`, `fusion_score`, `dense_rank`, `lexical_rank` are additive.
4. Grouping: chunks are grouped by video, ranked by fusion score then dense
   score, and up to 3 non-overlapping moments are kept (overlap tolerance 3 s).
   Video metadata is joined from `videos`, `channels`, `transcript_assets`.
   `thumbnail_url` and `jump_url` are constructed from the public YouTube id;
   the backend never fetches them.

Bengali: the English text-search config does tokenize Bengali into whole-word
lexemes, but it performs no stemming and natural questions often reduce to zero
overlap under AND/OR semantics. Hybrid degrades to dense-only when the lexical
leg returns nothing; a dedicated Bengali text-search config would be a future
migration, deliberately not added here.

## Eval harness

```powershell
$env:DATABASE_URL='postgresql+psycopg://<user>:<password>@127.0.0.1:5432/voxsearch_dev'
$env:VOXSEARCH_EMBEDDING_PYTHON='<repo>\backend\.venv-embedding\Scripts\python.exe'
$env:VOXSEARCH_EMBEDDING_MODEL_PATH='<HF cache snapshot>'
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
python scripts\eval_search.py --mode dense
python scripts\eval_search.py --mode hybrid --grouped
```

`eval/queries.json` contains 40 hand-labelled queries over seven synthetic
videos. It is a regression guard / comparison tool, NOT proof of real-world
quality.

Measured 2026-11-30 (single AMD Ryzen 9 9900X, 4 embedding threads):

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | median / p95 |
|---|---:|---:|---:|---:|---:|
| dense (baseline) | 0.974 | 1.000 | 1.000 | 0.982 | 0.195 / 0.254 s |
| dense after HNSW query | 0.974 | 1.000 | 1.000 | 0.982 | 0.152 / 0.201 s |
| hybrid | 0.974 | 0.974 | 0.974 | 0.974 | 0.233 / 0.255 s |
| dense grouped | 0.974 | 1.000 | 1.000 | 0.987 | 0.208 / 0.226 s |

Decision: keep `mode="dense"` as the API default; the UI explicitly requests
dense + `group_by="video"`.
