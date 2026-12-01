# Real caption workflow (M5b)

Nothing in `data/` is committed. All captions and manifests there belong to the
owner. The backend never fetches thumbnail or caption URLs over the network.

## 1. Export captions

In YouTube Studio, open the video → Subtitles → download the caption track as
WebVTT (`.vtt`). yt-dlp auto-caption exports (`.vtt` or `.srt`) are also
supported. Save them under `backend/data/transcripts/`. Do not edit the source
files; keep originals so the manifest can be reproduced.

## 2. Manifest

Copy `docs/dev/manifest.example.json` to `backend/data/manifest.json` and fill one
entry per video. Required fields:

- `file`: path relative to `backend/` (`.vtt` or `.srt`)
- `video_id`: the real 11-character YouTube id, not starting with `DEMO`
- `title`, `channel_id`, `channel_title`, `duration_seconds`, `language`
- `rights`: one of the allowed values (see below)
- `rights_note`: non-empty explanation of your permission
- `attest_rights`: `true` — you attest you have the right to index this content

Allowed rights values (existing code, no new values invented):

| Value | Meaning |
|---|---|
| `creator_permission` | The creator explicitly granted permission to index this content |
| `explicit_license` | The content is covered by an explicit license permitting indexing |

The existing fail-closed ingestion gate still checks that the rights record is
`active`, has a non-future `granted_at`, and is neither revoked nor expired.

## 3. Validate → dry-run → index

Set the embedding model path once in the shell (offline, local snapshot):

```powershell
$env:VOXSEARCH_EMBEDDING_MODEL_PATH = '<local bge-m3 snapshot path>'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\dev\index_real.ps1
```

The wrapper reads the password from the ignored dev-db file at runtime, prints
only host/port/db, sets `EMBEDDING_THREADS=8` and offline flags, runs
`validate-manifest`, then `dry-run`, asks you to type `INDEX`, and only then
runs `index-manifest`. Validation is pure offline; dry-run parses/chunks without
embedding or database writes. Warnings appear when the last cue ends more than
2% after the declared duration or more than 15% before it — check those before
confirming.

Individual commands from `backend/`:

```powershell
python scripts\index_transcript.py validate-manifest --manifest data\manifest.json
python scripts\index_transcript.py dry-run --manifest data\manifest.json
python scripts\index_transcript.py index-manifest --manifest data\manifest.json
python scripts\index_transcript.py list-videos
```

## 4. Write 30 good eval questions

Use `eval_template.py --non-demo --json` to get an outline of indexed chunks
(chunk index, `mm:ss–mm:ss`, first 60 characters) and a skeleton at
`eval/real_queries.json`. Fill the `query` field for exactly 30 rows:

- 10 literal-keyword questions using words that appear in the chosen chunk
- 10 paraphrases with **no shared content words** with that chunk
- 5 questions that are ambiguous across two or three videos but resolvable from
  specific details
- 5 negatives with no relevant video; leave `expected_video_ids` empty

Keep the pre-filled `expected_video_ids` and time window, or adjust them to the
chunk you actually used. Then run:

```powershell
python scripts\eval_search.py --queries ..\eval\real_queries.json --videos real --mode dense --grouped
python scripts\eval_search.py --queries ..\eval\real_queries.json --videos real --mode hybrid --grouped
```

Read Hit@1/3/5 and MRR at video level, window hit-rate at moment level, and the
negative-query top scores. On this small synthetic set dense remained the
default; compare both tables on your real set before changing it.

## 5. Delete a real video

```powershell
python scripts\index_transcript.py delete-video --youtube-video-id <real-id> --yes
```

The command prints row counts first, deletes only that video and its dependent
rows, and removes the channel only if it has no other videos. DEMO ids require
`--allow-demo`; use `wipe-demo --yes` for those.
