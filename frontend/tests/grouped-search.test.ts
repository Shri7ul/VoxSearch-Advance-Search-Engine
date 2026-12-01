import assert from "node:assert/strict";
import { test } from "node:test";
import {
  SearchApiError,
  buildSearchRequest,
  parseSearchResponse,
} from "../lib/search-api.ts";
import {
  formatMomentsTime,
  toVideoCardModel,
} from "../lib/result-cards.ts";

const GROUP = {
  youtube_video_id: "DEMOvid0001",
  title: "DEMO: Backpropagation",
  channel_title: "Synthetic Demo Lecture Channel",
  duration_seconds: 331,
  language: "en",
  thumbnail_url: "https://i.ytimg.com/vi/DEMOvid0001/hqdefault.jpg",
  best_score: 0.6941,
  moments: [
    {
      chunk_id: "11111111-1111-1111-1111-111111111111",
      start_ms: 0,
      end_ms: 31100,
      jump_url: "https://www.youtube.com/watch?v=DEMOvid0001&t=0s",
      snippet: "Backpropagation computes gradients.",
      dense_score: 0.6941,
      fusion_score: 0.0163,
    },
  ],
};

test("buildSearchRequest includes opt-in mode and grouping fields", () => {
  assert.deepEqual(
    buildSearchRequest("query", 5, { language: "bn" }, {
      mode: "dense",
      groupBy: "video",
      maxMomentsPerVideo: 2,
    }),
    {
      query: "query",
      top_k: 5,
      language: "bn",
      mode: "dense",
      group_by: "video",
      max_moments_per_video: 2,
    },
  );
});

test("parseSearchResponse accepts grouped results and empty groups", () => {
  const parsed = parseSearchResponse({
    query: "q",
    top_k: 5,
    count: 0,
    results: [],
    groups: [GROUP],
  });
  assert.equal(parsed.groups?.length, 1);
  assert.equal(parsed.groups?.[0].moments[0].dense_score, 0.6941);
  const empty = parseSearchResponse({ query: "q", top_k: 5, count: 0, results: [], groups: [] });
  assert.deepEqual(empty.groups, []);
});

test("parseSearchResponse rejects malformed groups", () => {
  assert.throws(
    () => parseSearchResponse({ query: "q", top_k: 5, count: 0, results: [], groups: "bad" }),
    SearchApiError,
  );
  assert.throws(
    () => parseSearchResponse({
      query: "q", top_k: 5, count: 0, results: [],
      groups: [{ ...GROUP, moments: [{ chunk_id: 1 }] }],
    }),
    SearchApiError,
  );
});

test("grouped payload tolerates a null fusion_score in dense mode", () => {
  const denseOnly = {
    ...GROUP,
    moments: [{ ...GROUP.moments[0], fusion_score: null }],
  };
  const parsed = parseSearchResponse({
    query: "q",
    top_k: 5,
    count: 0,
    results: [],
    groups: [denseOnly],
  });
  assert.equal(parsed.groups?.[0].moments[0].fusion_score, null);
});

test("grouped view model formats times, scores and jump links", () => {
  const card = toVideoCardModel(GROUP as never, 0);
  assert.equal(card.rank, 1);
  assert.equal(card.bestScoreLabel, "69.4%");
  assert.equal(card.moments[0].timeLabel, "0:00–0:31");
  assert.match(card.moments[0].jumpUrl, /^https:\/\/www\.youtube\.com\/watch\?v=/);
  assert.equal(formatMomentsTime(61000, 125000), "1:01–2:05");
});
