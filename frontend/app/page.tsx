"use client";

import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  MAX_QUERY_CHARACTERS,
  validateQuery,
} from "@/lib/search-input";
import {
  SearchApiClient,
  createRequestTracker,
  type SearchFilters,
  type SearchResultSnippet,
  type VideoGroup,
} from "@/lib/search-api";
import { toResultCardModel, toVideoCardModel } from "@/lib/result-cards";

/**
 * Goal 29 search homepage + Goal 30 API integration.
 *
 * Submitting validates locally, then POSTs the verbatim query to the existing
 * backend endpoint. Result cards (Goal 31), timestamp links (Goal 32) and
 * filters (Goal 33) are intentionally NOT implemented here.
 */
export default function HomePage() {
  const [query, setQuery] = useState("");
  const [language, setLanguage] = useState("");
  const [maxDurationSeconds, setMaxDurationSeconds] = useState("");
  const [status, setStatus] = useState<"idle" | "loading" | "success" | "error">(
    "idle",
  );
  const [message, setMessage] = useState("");
  const [results, setResults] = useState<SearchResultSnippet[]>([]);
  const [videoGroups, setVideoGroups] = useState<VideoGroup[]>([]);

  const baseUrl = process.env.NEXT_PUBLIC_API_BASE_URL;
  const client = useMemo(() => new SearchApiClient(undefined, baseUrl), [baseUrl]);
  const tracker = useMemo(() => createRequestTracker(), []);
  const inFlight = useRef(false);
  const resultCards = useMemo(
    () => results.map(toResultCardModel),
    [results],
  );
  const videoCards = useMemo(
    () => videoGroups.map(toVideoCardModel),
    [videoGroups],
  );

  // Abort in-flight work on unmount so a late response cannot touch dead state.
  useEffect(() => () => tracker.abortAll(), [tracker]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const validation = validateQuery(query);
    if (!validation.ok) {
      tracker.abortAll();
      inFlight.current = false;
      setStatus("error");
      setMessage(validation.error);
      setResults([]);
      return;
    }
    // Ignore a second submit while a request is already in flight.
    if (inFlight.current) return;

    const filters: SearchFilters = {
      language: language || null,
      maxDurationSeconds: maxDurationSeconds
        ? Number(maxDurationSeconds)
        : null,
    };
    const { id, controller } = tracker.next();
    inFlight.current = true;
    setStatus("loading");
    setMessage("Searching…");
    setResults([]);
    setVideoGroups([]);

    try {
      const response = await client.search(validation.value, controller.signal, filters, {
        mode: "dense",
        groupBy: "video",
        maxMomentsPerVideo: 3,
      });
      if (!tracker.isCurrent(id)) return; // stale response
      setResults(response.results);
      setVideoGroups(response.groups ?? []);
      setStatus("success");
      const total = response.groups?.length ?? response.count;
      setMessage(
        total === 0
          ? "No matching moments found."
          : `${total} matching video${total === 1 ? "" : "s"}.`,
      );
    } catch (error) {
      if (!tracker.isCurrent(id)) return; // stale failure
      if (error instanceof Error && error.name === "AbortError") return;
      setStatus("error");
      setMessage(error instanceof Error ? error.message : "Search failed.");
      setResults([]);
      setVideoGroups([]);
    } finally {
      if (tracker.isCurrent(id)) inFlight.current = false;
    }
  }

  function markFiltersChanged() {
    tracker.abortAll();
    inFlight.current = false;
    setStatus("idle");
    setMessage("Filters changed — submit to search.");
    setResults([]);
    setVideoGroups([]);
  }

  function resetFilters() {
    setLanguage("");
    setMaxDurationSeconds("");
    markFiltersChanged();
  }

  return (
    <main className="home">
      <section className="hero">
        <h1>VoxSearch</h1>
        <p className="tagline">
          Search what was actually said in a video — not just its title.
        </p>

        <form className="search-form" onSubmit={handleSubmit} noValidate>
          <label className="sr-only" htmlFor="search-query">
            Search query
          </label>
          <input
            id="search-query"
            name="query"
            type="search"
            value={query}
            maxLength={MAX_QUERY_CHARACTERS}
            placeholder="Describe what you remember from a video…"
            autoComplete="off"
            aria-busy={status === "loading"}
            onChange={(event) => setQuery(event.target.value)}
          />
          <button type="submit" disabled={status === "loading"}>
            {status === "loading" ? "Searching…" : "Search transcripts"}
          </button>
        </form>

        <fieldset className="filters" disabled={status === "loading"}>
          <legend>Refine results</legend>
          <div className="filters__row">
            <label htmlFor="filter-language">Language</label>
            <select
              id="filter-language"
              value={language}
              onChange={(event) => {
                setLanguage(event.target.value);
                markFiltersChanged();
              }}
            >
              <option value="">Any language</option>
              <option value="en">English</option>
              <option value="bn">Bangla</option>
            </select>

            <label htmlFor="filter-duration">Video duration</label>
            <select
              id="filter-duration"
              value={maxDurationSeconds}
              onChange={(event) => {
                setMaxDurationSeconds(event.target.value);
                markFiltersChanged();
              }}
            >
              <option value="">Any duration</option>
              <option value="300">Up to 5 minutes</option>
              <option value="900">Up to 15 minutes</option>
              <option value="3600">Up to 1 hour</option>
            </select>

            <button type="button" className="filters__reset" onClick={resetFilters}>
              Clear filters
            </button>
          </div>
          {(language !== "" || maxDurationSeconds !== "") && (
            <p className="filters__active" data-testid="active-filters">
              Active filters: {language || "any language"} ·{" "}
              {maxDurationSeconds ? `≤ ${Number(maxDurationSeconds) / 60} min` : "any duration"}
            </p>
          )}
        </fieldset>

        <p
          className={`status ${status}`}
          role="status"
          aria-live="polite"
          data-status={status}
        >
          {message}
        </p>

        {status === "success" && videoCards.length > 0 && (
          <ol className="results" aria-label="Search results">
            {videoCards.map((card) => (
              <li key={card.youtubeVideoId} className="result-card video-card">
                <div className="result-card__head">
                  <span className="result-card__rank" aria-hidden="true">{card.rank}</span>
                  <div className="result-card__meta">
                    <span>{card.title}</span>
                    <span>{card.channelTitle}</span>
                    <span>{card.durationLabel}</span>
                    <span>Best match {card.bestScoreLabel}</span>
                  </div>
                </div>
                {/* Thumbnails may 404 for DEMO ids; onError swaps in a placeholder. */}
                <img
                  className="video-card__thumb"
                  src={card.thumbnailUrl}
                  alt=""
                  onError={(event) => {
                    event.currentTarget.style.visibility = "hidden";
                  }}
                />
                <ol className="moments">
                  {card.moments.map((moment) => (
                    <li key={moment.chunkId} className="moment">
                      <a
                        className="result-card__timestamp"
                        href={moment.jumpUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        aria-label={`Open at ${moment.timeLabel}`}
                      >
                        Open at {moment.timeLabel}
                      </a>
                      <span>{moment.scoreLabel}</span>
                      <p>{moment.snippet}</p>
                    </li>
                  ))}
                </ol>
              </li>
            ))}
          </ol>
        )}

        {status === "success" && videoCards.length === 0 && resultCards.length > 0 && (
          <ol className="results" aria-label="Search results">
            {resultCards.map((card) => (
              <li key={card.id} className="result-card">
                <div className="result-card__head">
                  <span className="result-card__rank" aria-hidden="true">
                    {card.rank}
                  </span>
                  <div className="result-card__meta">
                    {card.videoLabel !== null && (
                      <span>Video {card.videoLabel}</span>
                    )}
                    {card.transcriptLabel !== null && (
                      <span>Transcript {card.transcriptLabel}</span>
                    )}
                    {card.chunkLabel !== null && <span>{card.chunkLabel}</span>}
                  </div>
                </div>
                <p className="result-card__text">{card.text}</p>
                <div className="result-card__foot">
                  {card.timestampUrl !== null ? (
                    <a
                      className="result-card__timestamp"
                      href={card.timestampUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      aria-label={`Open video at ${card.timing}`}
                    >
                      {card.timing}
                    </a>
                  ) : (
                    <span>{card.timing}</span>
                  )}
                  {card.relevance !== null && <span>{card.relevance}</span>}
                  {card.precisionLabel !== null && (
                    <span>{card.precisionLabel}</span>
                  )}
                  {card.modelLabel !== null && <span>{card.modelLabel}</span>}
                </div>
              </li>
            ))}
          </ol>
        )}

        <p className="note">
          Results are grouped by video with up to three non-overlapping moments
          each. Thumbnails and jump links are built from the video id; DEMO ids
          are synthetic and show a placeholder thumbnail.
        </p>
      </section>
    </main>
  );
}
