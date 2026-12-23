"use client";

import * as React from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import {
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Eye,
  EyeOff,
  SearchCheck,
  X,
} from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { resolveMediaUrl } from "@/lib/api/client";
import {
  formatBytes,
  formatDurationMs,
  formatScore,
  scoreTypeLabel,
} from "@/lib/formatting/format";
import { Button, Panel, StatusPill } from "@/components/ui/primitives";
import { BoundingBoxOverlay } from "@/components/visualization/BoundingBoxOverlay";
import { VideoTimestampPlayer } from "@/components/video/VideoPlayerModal";
import type { UnifiedSearchResponseData, UnifiedSearchResultOut } from "@/types/api";

export function ResultDetailDrawer({
  hit,
  responseMeta,
  onClose,
  onSearchSimilar,
  onSearchRegion,
}: {
  hit: UnifiedSearchResultOut | null;
  responseMeta?: UnifiedSearchResponseData | null;
  onClose: () => void;
  onSearchSimilar: (hit: UnifiedSearchResultOut) => void;
  onSearchRegion: (regionId: string, label: string, thumbUrl: string | null) => void;
}) {
  const [showBoxes, setShowBoxes] = React.useState(true);
  const [selectedRegionId, setSelectedRegionId] = React.useState<string | null>(
    hit?.result_type === "region" ? hit.region_id : null,
  );
  const [showTechnical, setShowTechnical] = React.useState(false);

  const isVideo =
    hit?.result_type === "video" ||
    hit?.result_type === "video_frame" ||
    hit?.result_type === "video_segment";

  const mediaQuery = useQuery({
    queryKey: ["media", hit?.parent_media_id],
    queryFn: () => api.getMedia(hit!.parent_media_id),
    enabled: Boolean(hit?.parent_media_id),
  });

  const regionsQuery = useQuery({
    queryKey: ["media", hit?.parent_media_id, "regions"],
    queryFn: () => api.getMediaRegions(hit!.parent_media_id),
    enabled: Boolean(hit?.parent_media_id && !isVideo),
  });

  const framesQuery = useQuery({
    queryKey: ["media", hit?.parent_media_id, "video-frames"],
    queryFn: () => api.getVideoFrames(hit!.parent_media_id),
    enabled: Boolean(hit?.parent_media_id && isVideo),
  });

  const segmentsQuery = useQuery({
    queryKey: ["media", hit?.parent_media_id, "video-segments"],
    queryFn: () => api.getVideoSegments(hit!.parent_media_id),
    enabled: Boolean(hit?.parent_media_id && isVideo),
  });

  const [seekMs, setSeekMs] = React.useState<number | null>(
    hit &&
      (hit.result_type === "video" ||
        hit.result_type === "video_frame" ||
        hit.result_type === "video_segment")
      ? (hit.representative_timestamp_ms ?? hit.start_timestamp_ms ?? 0)
      : null,
  );

  React.useEffect(() => {
    if (!hit) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [hit, onClose]);

  if (!hit) return null;

  const asset = mediaQuery.data;
  const contentUrl = resolveMediaUrl(hit.content_url);
  const regions = regionsQuery.data?.items ?? [];
  const overlayRegions =
    regions.length > 0
      ? regions.map((r) => ({
          id: r.id,
          class_label: r.class_label,
          confidence: r.confidence,
          bbox_xyxy: r.bbox_xyxy,
        }))
      : hit.result_type === "region"
        ? [
            {
              id: hit.region_id,
              class_label: hit.object_class,
              confidence: hit.detection_confidence,
              bbox_xyxy: hit.bbox_xyxy,
            },
          ]
        : [];

  const imgWidth =
    asset?.width ?? (hit.result_type === "region" ? hit.source_width : 800);
  const imgHeight =
    asset?.height ?? (hit.result_type === "region" ? hit.source_height : 600);

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/55 backdrop-blur-[1px]"
      role="dialog"
      aria-modal="true"
      aria-label={`Search result details: ${hit.display_title}`}
    >
      <div className="fixed inset-0" onClick={onClose} />
      <aside className="relative z-10 flex h-full w-full max-w-2xl flex-col overflow-y-auto border-l border-[var(--border-strong)] bg-[var(--bg-surface)] p-5 shadow-[var(--shadow-panel)]">
        <div className="flex items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-xs font-semibold text-[var(--accent)] tabular-nums">
                Rank #{hit.rank}
              </span>
              <StatusPill tone="neutral">{hit.result_type.replaceAll("_", " ")}</StatusPill>
              {hit.result_type === "region" ? (
                <StatusPill tone="success">{hit.object_class}</StatusPill>
              ) : null}
            </div>
            <h3 className="mt-1 truncate text-base font-semibold text-[var(--text-primary)]">
              {hit.display_title}
            </h3>
          </div>
          <button
            type="button"
            aria-label="Close detail panel"
            onClick={onClose}
            className="rounded p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-4 space-y-4">
          {/* Media Preview Stage */}
          {isVideo ? (
            <div className="space-y-3">
              <VideoTimestampPlayer
                src={contentUrl}
                posterUrl={resolveMediaUrl(hit.frame_thumbnail_url || hit.thumbnail_url)}
                targetSeekMs={seekMs}
                activeStartMs={hit.start_timestamp_ms}
                activeEndMs={hit.end_timestamp_ms}
                onClearSeek={() => setSeekMs(null)}
                title={hit.display_title}
              />

              {segmentsQuery.data?.items && segmentsQuery.data.items.length > 0 ? (
                <div>
                  <p className="mb-1.5 text-xs font-medium text-[var(--text-secondary)]">
                    Indexed Video Segments ({segmentsQuery.data.items.length})
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {segmentsQuery.data.items.map((seg) => (
                      <button
                        key={seg.id}
                        type="button"
                        onClick={() => setSeekMs(seg.start_timestamp_ms)}
                        className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] px-2 py-1 font-mono text-[11px] text-[var(--text-secondary)] hover:border-[var(--accent)] hover:text-[var(--text-primary)] cursor-pointer"
                      >
                        {formatDurationMs(seg.start_timestamp_ms)} –{" "}
                        {formatDurationMs(seg.end_timestamp_ms)}
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}

              {framesQuery.data?.items && framesQuery.data.items.length > 0 ? (
                <div>
                  <p className="mb-1.5 text-xs font-medium text-[var(--text-secondary)]">
                    Sampled Keyframes ({framesQuery.data.items.length})
                  </p>
                  <div className="grid grid-cols-4 gap-2 sm:grid-cols-6">
                    {framesQuery.data.items.slice(0, 18).map((fr) => (
                      <button
                        key={fr.id}
                        type="button"
                        onClick={() => setSeekMs(fr.timestamp_ms)}
                        className="overflow-hidden rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] text-left hover:border-[var(--accent)] cursor-pointer"
                      >
                        {fr.thumbnail_url ? (
                          <img
                            src={resolveMediaUrl(fr.thumbnail_url)}
                            alt={`Frame at ${formatDurationMs(fr.timestamp_ms)}`}
                            className="aspect-video w-full object-cover"
                          />
                        ) : null}
                        <span className="block px-1 py-0.5 font-mono text-[10px] text-[var(--text-muted)] tabular-nums">
                          {formatDurationMs(fr.timestamp_ms)}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}
            </div>
          ) : (
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs text-[var(--text-secondary)]">
                  {imgWidth} × {imgHeight}px
                  {asset ? ` · ${formatBytes(asset.file_size_bytes)} · ${asset.mime_type}` : ""}
                </span>
                {overlayRegions.length > 0 ? (
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => setShowBoxes((v) => !v)}
                  >
                    {showBoxes ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                    {showBoxes ? "Hide boxes" : `Show boxes (${overlayRegions.length})`}
                  </Button>
                ) : null}
              </div>

              <BoundingBoxOverlay
                imageUrl={contentUrl}
                alt={hit.display_title}
                sourceWidth={imgWidth}
                sourceHeight={imgHeight}
                regions={overlayRegions}
                selectedRegionId={selectedRegionId}
                showBoxes={showBoxes}
                onSelectRegion={(r) => setSelectedRegionId(r.id)}
              />

              {overlayRegions.length > 0 ? (
                <div className="space-y-1.5">
                  <p className="text-xs font-medium text-[var(--text-secondary)]">
                    Detected Regions ({overlayRegions.length})
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {overlayRegions.map((reg) => {
                      const active = selectedRegionId === reg.id;
                      return (
                        <button
                          key={reg.id}
                          type="button"
                          onClick={() => setSelectedRegionId(reg.id)}
                          className={`rounded border px-2 py-1 text-xs cursor-pointer ${
                            active
                              ? "border-[var(--success)] bg-[var(--success-muted)] text-[var(--success)]"
                              : "border-[var(--border-subtle)] bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          {reg.class_label}
                          {reg.confidence != null ? ` (${reg.confidence.toFixed(2)})` : ""}
                        </button>
                      );
                    })}
                  </div>
                  {selectedRegionId ? (
                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={() => {
                        const chosen = overlayRegions.find((x) => x.id === selectedRegionId);
                        if (chosen) {
                          onSearchRegion(
                            chosen.id,
                            `${hit.display_title} [${chosen.class_label}]`,
                            resolveMediaUrl(hit.thumbnail_url),
                          );
                          onClose();
                        }
                      }}
                    >
                      <SearchCheck className="h-3.5 w-3.5" />
                      Search by selected region
                    </Button>
                  ) : null}
                </div>
              ) : null}
            </div>
          )}

          {/* Action Bar */}
          <div className="flex flex-wrap items-center gap-2 border-y border-[var(--border-subtle)] py-3">
            <Button
              size="sm"
              variant="secondary"
              onClick={() => {
                onSearchSimilar(hit);
                onClose();
              }}
            >
              <SearchCheck className="h-3.5 w-3.5" />
              Use as search reference
            </Button>
            <Link
              href={`/library/${hit.parent_media_id}`}
              className="inline-flex h-7 items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--border-strong)]"
            >
              Open full media page
              <ExternalLink className="h-3 w-3" />
            </Link>
          </div>

          {/* Score Breakdown & Explanation */}
          <Panel className="bg-[var(--bg-app)] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <p className="text-xs font-semibold text-[var(--text-primary)]">
                  Score Breakdown & Retrieval Explanation
                </p>
                <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                  {responseMeta?.score_semantics ||
                    "Relevance scores are uncalibrated ranking signals, not calibrated probabilities."}
                </p>
              </div>
              <div className="text-right">
                <span className="block text-[11px] text-[var(--text-secondary)]">
                  {scoreTypeLabel(hit.score_type)}
                </span>
                <span className="font-mono text-sm font-semibold text-[var(--text-primary)] tabular-nums">
                  {formatScore(hit.ranking_score)}
                </span>
              </div>
            </div>

            {Object.keys(hit.component_scores).length > 0 ? (
              <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
                {Object.entries(hit.component_scores).map(([key, val]) => (
                  <div
                    key={key}
                    className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5"
                  >
                    <span className="block truncate text-[10px] text-[var(--text-muted)]">
                      {key.replaceAll("_", " ")}
                    </span>
                    <span className="font-mono text-xs font-medium text-[var(--text-primary)] tabular-nums">
                      {val != null ? formatScore(val) : "—"}
                    </span>
                  </div>
                ))}
              </div>
            ) : null}

            <button
              type="button"
              onClick={() => setShowTechnical((v) => !v)}
              className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-[var(--accent)] cursor-pointer"
            >
              {showTechnical ? (
                <>
                  <ChevronUp className="h-3.5 w-3.5" /> Hide technical trace
                </>
              ) : (
                <>
                  <ChevronDown className="h-3.5 w-3.5" /> Inspect model, index & filter trace
                </>
              )}
            </button>

            {showTechnical ? (
              <div className="mt-2.5 space-y-2 border-t border-[var(--border-subtle)] pt-2.5 font-mono text-[11px] text-[var(--text-secondary)]">
                <p>strategy: {hit.retrieval_strategy}</p>
                <p>
                  model: {hit.model_identifier ?? "—"} ({hit.model_revision?.slice(0, 12) ?? "—"})
                </p>
                <p>
                  index: {hit.index_name ?? "—"} (gen {hit.index_generation ?? "—"})
                </p>
                {hit.explanation ? (
                  <pre className="max-h-40 overflow-auto rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2 text-[11px]">
                    {JSON.stringify(hit.explanation, null, 2)}
                  </pre>
                ) : null}
                {responseMeta?.applied_filters &&
                Object.keys(responseMeta.applied_filters).length > 0 ? (
                  <pre className="max-h-32 overflow-auto rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2 text-[11px]">
                    {JSON.stringify(responseMeta.applied_filters, null, 2)}
                  </pre>
                ) : null}
              </div>
            ) : null}
          </Panel>
        </div>
      </aside>
    </div>
  );
}

