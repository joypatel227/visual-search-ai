"use client";

import * as React from "react";
import { Box, Eye, Film, Info, SearchCheck } from "lucide-react";
import { resolveMediaUrl } from "@/lib/api/client";
import {
  formatScore,
  formatTimestampRangeMs,
  scoreTypeLabel,
} from "@/lib/formatting/format";
import { Button, StatusPill } from "@/components/ui/primitives";
import type { UnifiedSearchResultOut } from "@/types/api";

export function SearchResultCard({
  hit,
  viewMode = "grid",
  selected = false,
  onSelect,
  onSearchSimilar,
}: {
  hit: UnifiedSearchResultOut;
  viewMode?: "grid" | "list";
  selected?: boolean;
  onSelect: (hit: UnifiedSearchResultOut) => void;
  onSearchSimilar: (hit: UnifiedSearchResultOut) => void;
}) {
  const thumbSrc = resolveMediaUrl(
    hit.result_type === "video_frame" && hit.frame_thumbnail_url
      ? hit.frame_thumbnail_url
      : hit.thumbnail_url || hit.content_url,
  );
  const isVideo =
    hit.result_type === "video" ||
    hit.result_type === "video_frame" ||
    hit.result_type === "video_segment";
  const isRegion = hit.result_type === "region";

  if (viewMode === "list") {
    return (
      <article
        className={`flex items-center justify-between gap-4 rounded-lg border p-3 transition-colors ${
          selected
            ? "border-[var(--accent)] bg-[var(--accent-muted)]/30"
            : "border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
        }`}
      >
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={() => onSelect(hit)}
            className="relative h-14 w-20 shrink-0 overflow-hidden rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] cursor-pointer"
          >
            {thumbSrc ? (
              <img
                src={thumbSrc}
                alt={hit.display_title}
                loading="lazy"
                decoding="async"
                className="h-full w-full object-cover"
              />
            ) : null}
          </button>
          <div className="min-w-0 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-xs text-[var(--text-muted)] tabular-nums">
                #{hit.rank}
              </span>
              <button
                type="button"
                onClick={() => onSelect(hit)}
                className="truncate text-left text-sm font-medium text-[var(--text-primary)] hover:text-[var(--accent)] cursor-pointer"
              >
                {hit.display_title}
              </button>
              <StatusPill tone="neutral">{hit.result_type.replaceAll("_", " ")}</StatusPill>
              {isRegion ? <StatusPill tone="accent">{hit.object_class}</StatusPill> : null}
              {isVideo ? (
                <StatusPill tone="accent">
                  {formatTimestampRangeMs(hit.start_timestamp_ms, hit.end_timestamp_ms)}
                </StatusPill>
              ) : null}
            </div>
            <p className="text-xs text-[var(--text-secondary)]">
              {scoreTypeLabel(hit.score_type)}:{" "}
              <span className="font-mono text-[var(--text-primary)] tabular-nums">
                {formatScore(hit.ranking_score)}
              </span>{" "}
              <span className="text-[var(--text-muted)]">· {hit.retrieval_strategy}</span>
            </p>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          <Button size="sm" variant="secondary" onClick={() => onSearchSimilar(hit)}>
            <SearchCheck className="h-3.5 w-3.5" />
            Similar
          </Button>
          <Button size="sm" variant="ghost" onClick={() => onSelect(hit)}>
            <Info className="h-3.5 w-3.5" />
            Details
          </Button>
        </div>
      </article>
    );
  }

  return (
    <article
      className={`group flex flex-col overflow-hidden rounded-lg border transition-colors ${
        selected
          ? "border-[var(--accent)] bg-[var(--accent-muted)]/20"
          : "border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
      }`}
    >
      <button
        type="button"
        onClick={() => onSelect(hit)}
        aria-label={`Preview ${hit.display_title} (rank ${hit.rank})`}
        className="relative aspect-[16/10] w-full overflow-hidden border-b border-[var(--border-subtle)] bg-[#0b0c0e] cursor-pointer"
      >
        {thumbSrc ? (
          <img
            src={thumbSrc}
            alt={hit.display_title}
            loading="lazy"
            decoding="async"
            className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
          />
        ) : null}

        {isRegion && hit.source_width > 0 && hit.source_height > 0 ? (
          <svg
            viewBox={`0 0 ${hit.source_width} ${hit.source_height}`}
            preserveAspectRatio="xMidYMid slice"
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 h-full w-full"
          >
            <rect
              x={hit.bbox_xyxy[0]}
              y={hit.bbox_xyxy[1]}
              width={Math.max(2, hit.bbox_xyxy[2] - hit.bbox_xyxy[0])}
              height={Math.max(2, hit.bbox_xyxy[3] - hit.bbox_xyxy[1])}
              fill="rgba(91, 175, 137, 0.14)"
              stroke="#5BAF89"
              strokeWidth={Math.max(2, hit.source_width * 0.008)}
            />
          </svg>
        ) : null}

        <div className="absolute top-2 left-2 flex items-center gap-1.5">
          <span className="rounded bg-black/75 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-white tabular-nums">
            #{hit.rank}
          </span>
          {isRegion ? (
            <span className="inline-flex items-center gap-1 rounded bg-black/75 px-1.5 py-0.5 text-[11px] font-medium text-[#5BAF89]">
              <Box className="h-3 w-3" />
              {hit.object_class}
            </span>
          ) : null}
          {isVideo ? (
            <span className="inline-flex items-center gap-1 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[11px] text-[#A0BBFF] tabular-nums">
              <Film className="h-3 w-3" />
              {formatTimestampRangeMs(hit.start_timestamp_ms, hit.end_timestamp_ms)}
            </span>
          ) : null}
        </div>
      </button>

      <div className="flex flex-1 flex-col justify-between gap-2.5 p-3">
        <div>
          <p className="truncate text-xs font-medium text-[var(--text-primary)]" title={hit.display_title}>
            {hit.display_title}
          </p>
          <div className="mt-1 flex items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
            <span>{scoreTypeLabel(hit.score_type)}</span>
            <span className="font-mono font-semibold text-[var(--text-primary)] tabular-nums">
              {formatScore(hit.ranking_score)}
            </span>
          </div>
        </div>

        <div className="flex items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-2">
          <Button size="sm" variant="ghost" onClick={() => onSelect(hit)} className="h-7 px-2 text-xs">
            <Eye className="h-3.5 w-3.5" />
            Inspect
          </Button>
          <Button
            size="sm"
            variant="secondary"
            onClick={() => onSearchSimilar(hit)}
            className="h-7 px-2 text-xs"
          >
            <SearchCheck className="h-3.5 w-3.5" />
            Similar
          </Button>
        </div>
      </div>
    </article>
  );
}

