# Manual browser E2E checklist (M4)

No browser-automation library (Playwright/Puppeteer/Selenium driver) is present
in `frontend/node_modules`, so no browser verification was performed by a tool.
Use this checklist in a normal browser after starting the API and frontend as
described in `RUN_LOCAL.md`.

Setup:

1. Start the API with `scripts/dev/run_api.ps1`; wait for `/health` to return 200.
2. Start the frontend with `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000` and
   `npm run dev`; open `http://localhost:3000`.
3. Open DevTools → Console and Network before submitting.

## Queries to try

| Query | Expected top card |
|---|---|
| How does backpropagation work in neural networks? | backpropagation lecture (`DEMOvid0001`) |
| what is the attention mechanism in transformers | transformers lecture (`DEMOvid0002`) |
| how do convolutional filters detect edges | CNN lecture (`DEMOvid0003`) |
| how to feed a sourdough starter | sourdough lecture (`DEMOvid0004`) |
| fix a puncture in a bike tube | bicycle repair (`DEMOvid0005`) |
| how should I split my monthly income | budgeting (`DEMOvid0006`) |
| নিউরাল নেটওয়ার্ক কীভাবে শেখে? | Bengali lesson (`DEMOvid0007`) |
| history of the Roman Empire | no relevant demo content; low-scored unrelated hits |

## What each result card should show

- Rank (1-based), short video id, short transcript id, `Chunk N` label.
- Snippet text (the stored chunk text, now with proper spaces between sentences).
- Timing formatted as `m:ss.mmm – m:ss.mmm`.
- `Relevance <score>` with score in `[-1, 1]`.
- Model label `BAAI/bge-m3` and precision `segment_level`.
- A timestamp link of the form
  `https://www.youtube.com/watch?v=<11-char id>&t=<whole seconds>s`.

The `DEMO*` ids are synthetic; clicking the link will open YouTube with an
invalid video id. That is expected for demo data — verify only the URL shape
and the `t=` value (floor of the card's start seconds).

## Filters

- Language `en` should keep only English cards; `bn` should show only the four
  Bengali chunks (DEMOvid0007).
- Duration `Up to 5 minutes` filters by `max_duration_seconds=300` and should
  exclude longer videos.
- Clearing filters restores all results.

## M5a grouped video cards

The UI now sends `mode="dense"`, `group_by="video"` and
`max_moments_per_video=3`, so the page renders **one card per video** instead of
one card per chunk.

Expected video order (the eight smoke queries above):

1. backpropagation → `DEMOvid0001`
2. attention → `DEMOvid0002`
3. CNN → `DEMOvid0003`
4. sourdough → `DEMOvid0004`
5. bike tube → `DEMOvid0005`
6. budgeting → `DEMOvid0006`
7. Bengali → `DEMOvid0007`
8. Roman Empire → no relevant demo content (empty state text should read
   `No matching moments found.`)

Each video card must show: rank, title, channel title, rounded duration,
`Best match NN.N%`, a thumbnail image, and up to three moments. Because the
`DEMO*` ids are synthetic, the thumbnail request will fail and the UI hides the
broken image (placeholder behavior) — this is expected, not a CORS error.

Each moment must show `Open at m:ss` linking to
`https://www.youtube.com/watch?v=<id>&t=<floor(start seconds)>s` with
`target="_blank"` and `rel="noopener noreferrer"`, a `NN.N%` score, and a snippet
of at most 300 characters. Text must be rendered as plain text, never as HTML.

## If something goes wrong

- **CORS error in console:** confirm the API printed
  `CORS_ALLOW_ORIGINS=http://localhost:3000,...` and the browser origin is
  exactly `http://localhost:3000` (not `127.0.0.1:3000`).
- **503 from API:** check the dev database container health. Search should
  recover without restarting the API once the container is healthy.
- **Slow first search:** the first request after a fresh API restart may include
  model reload; check the API log for startup/warm-up lines.
- **No cards but status 200:** inspect the Network response JSON; `count`
  must equal `results.length` and each hit must include `text`, `start_ms`,
  `end_ms`, `score` and `youtube_video_id`.
