/**
 * Goal 31 / M5a — pure view-model construction for transcript result cards.
 *
 * Only fields actually returned by the backend are consumed. No links are
 * invented by this module except formatting existing verified URLs.
 */
import type {
  SearchResultSnippet,
  VideoGroup,
  VideoMoment,
} from "./search-api.ts";
import { buildYouTubeTimestampUrl } from "./youtube-link.ts";

export type ResultCardModel = {
  id: string;
  rank: number;
  videoLabel: string | null;
  transcriptLabel: string | null;
  chunkLabel: string | null;
  text: string;
  timing: string;
  timestampUrl: string | null;
  relevance: string | null;
  modelLabel: string | null;
  precisionLabel: string | null;
};

export type VideoCardModel = {
  rank: number;
  youtubeVideoId: string;
  title: string;
  channelTitle: string;
  durationLabel: string;
  language: string;
  thumbnailUrl: string;
  bestScoreLabel: string;
  moments: Array<{
    chunkId: string;
    timeLabel: string;
    jumpUrl: string;
    snippet: string;
    scoreLabel: string;
  }>;
};

/** Format integer milliseconds as `m:ss.mmm` without locale dependence. */
export function formatTimestamp(milliseconds: number): string {
  if (!Number.isInteger(milliseconds) || milliseconds < 0) return "—";
  const minutes = Math.floor(milliseconds / 60000);
  const seconds = Math.floor((milliseconds % 60000) / 1000);
  const millis = milliseconds % 1000;
  return `${minutes}:${String(seconds).padStart(2, "0")}.${String(millis).padStart(3, "0")}`;
}

/** Whole-second `mm:ss–mm:ss` label for a grouped moment. */
export function formatMomentsTime(startMs: number, endMs: number): string {
  const format = (ms: number): string => {
    const total = Math.floor(ms / 1000);
    const minutes = Math.floor(total / 60);
    const seconds = total % 60;
    return `${minutes}:${String(seconds).padStart(2, "0")}`;
  };
  return `${format(startMs)}–${format(endMs)}`;
}

function nonEmpty(value: string | undefined): string | null {
  if (typeof value !== "string" || value.trim().length === 0) return null;
  return value;
}

function shortId(value: string | undefined): string | null {
  const clean = nonEmpty(value);
  if (clean === null) return null;
  return clean.length > 8 ? `${clean.slice(0, 8)}…` : clean;
}

/** Build one deterministic card model from a parsed SearchHit. */
export function toResultCardModel(
  result: SearchResultSnippet,
  index: number,
): ResultCardModel {
  return {
    id: result.id,
    rank: index + 1,
    videoLabel: shortId(result.video_id),
    transcriptLabel: shortId(result.transcript_asset_id),
    chunkLabel:
      typeof result.chunk_index === "number" ? `Chunk ${result.chunk_index}` : null,
    text: result.text,
    timing: `${formatTimestamp(result.start_ms)} – ${formatTimestamp(result.end_ms)}`,
    timestampUrl: buildYouTubeTimestampUrl(
      result.youtube_video_id,
      result.start_ms,
    ),
    relevance:
      typeof result.score === "number" && Number.isFinite(result.score)
        ? `Relevance ${result.score.toFixed(3)}`
        : null,
    modelLabel: nonEmpty(result.model_id),
    precisionLabel: nonEmpty(result.timestamp_precision),
  };
}

/** Build one grouped video card model from a backend VideoGroup. */
export function toVideoCardModel(
  group: VideoGroup,
  index: number,
): VideoCardModel {
  return {
    rank: index + 1,
    youtubeVideoId: group.youtube_video_id,
    title: group.title,
    channelTitle: group.channel_title,
    durationLabel: `${Math.round(group.duration_seconds / 60)} min`,
    language: group.language,
    thumbnailUrl: group.thumbnail_url,
    bestScoreLabel: `${(group.best_score * 100).toFixed(1)}%`,
    moments: group.moments.map((moment: VideoMoment) => ({
      chunkId: moment.chunk_id,
      timeLabel: formatMomentsTime(moment.start_ms, moment.end_ms),
      jumpUrl: moment.jump_url,
      snippet: moment.snippet,
      scoreLabel: `${(moment.dense_score * 100).toFixed(1)}%`,
    })),
  };
}
