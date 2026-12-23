"use client";

import * as React from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeft,
  Box,
  CheckCircle2,
  Eye,
  EyeOff,
  SearchCheck,
  Trash2,
} from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { resolveMediaUrl } from "@/lib/api/client";
import {
  formatBytes,
  formatDurationMs,
  formatFrameRate,
  formatUtcDate,
} from "@/lib/formatting/format";
import { createCaptionSchema } from "@/lib/validation/schemas";
import { ProcessMediaDialog } from "@/components/media/ProcessMediaDialog";
import { BoundingBoxOverlay } from "@/components/visualization/BoundingBoxOverlay";
import { VideoTimestampPlayer } from "@/components/video/VideoPlayerModal";
import {
  Button,
  Dialog,
  DialogContent,
  DialogTrigger,
  Input,
  Panel,
  StatusPill,
} from "@/components/ui/primitives";
import { ErrorBanner, SkeletonBlock } from "@/components/ui/states";

export default function MediaDetailPage() {
  const params = useParams<{ id: string }>();
  const mediaId = params.id;
  const router = useRouter();
  const queryClient = useQueryClient();

  const [showBoxes, setShowBoxes] = React.useState(true);
  const [selectedRegionId, setSelectedRegionId] = React.useState<string | null>(null);
  const [seekMs, setSeekMs] = React.useState<number | null>(null);
  const [captionText, setCaptionText] = React.useState("");
  const [captionError, setCaptionError] = React.useState<string | null>(null);
  const [deleteDialogOpen, setDeleteDialogOpen] = React.useState(false);
  const [deleteNote, setDeleteNote] = React.useState<string | null>(null);

  const mediaQuery = useQuery({
    queryKey: ["media", mediaId],
    queryFn: () => api.getMedia(mediaId),
  });

  const statusQuery = useQuery({
    queryKey: ["media", mediaId, "status"],
    queryFn: () => api.getMediaStatus(mediaId),
  });

  const isVideo = mediaQuery.data?.media_type === "video";

  const regionsQuery = useQuery({
    queryKey: ["media", mediaId, "regions"],
    queryFn: () => api.getMediaRegions(mediaId),
    enabled: Boolean(mediaQuery.data && !isVideo),
  });

  const videoMetaQuery = useQuery({
    queryKey: ["media", mediaId, "video-meta"],
    queryFn: () => api.getVideoMetadata(mediaId),
    enabled: Boolean(mediaQuery.data && isVideo),
  });

  const videoFramesQuery = useQuery({
    queryKey: ["media", mediaId, "video-frames"],
    queryFn: () => api.getVideoFrames(mediaId),
    enabled: Boolean(mediaQuery.data && isVideo),
  });

  const videoSegmentsQuery = useQuery({
    queryKey: ["media", mediaId, "video-segments"],
    queryFn: () => api.getVideoSegments(mediaId),
    enabled: Boolean(mediaQuery.data && isVideo),
  });

  const detectMutation = useMutation({
    mutationFn: () => api.detectMediaObjects(mediaId, false),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["media", mediaId] });
      void queryClient.invalidateQueries({ queryKey: ["media", mediaId, "status"] });
      void queryClient.invalidateQueries({ queryKey: ["media", mediaId, "regions"] });
    },
  });

  const captionMutation = useMutation({
    mutationFn: (caption: string) => api.addMediaCaption(mediaId, { caption, language: "en" }),
    onSuccess: () => {
      setCaptionText("");
      setCaptionError(null);
      void queryClient.invalidateQueries({ queryKey: ["media", mediaId] });
      void queryClient.invalidateQueries({ queryKey: ["media", mediaId, "status"] });
    },
  });

  const deleteMutation = useMutation({
    mutationFn: () => api.deleteMedia(mediaId, { force: true }),
    onSuccess: () => {
      setDeleteDialogOpen(false);
      setDeleteNote(
        "Media permanently deleted. Any affected vector indexes were automatically marked stale — open Indexes to synchronize.",
      );
      void queryClient.invalidateQueries({ queryKey: ["media"] });
      void queryClient.invalidateQueries({ queryKey: ["indexes"] });
    },
  });

  if (mediaQuery.isLoading) {
    return (
      <div className="mx-auto max-w-6xl space-y-4">
        <SkeletonBlock className="h-10 w-56" />
        <SkeletonBlock className="h-96" />
      </div>
    );
  }

  if (mediaQuery.isError) {
    return (
      <div className="mx-auto max-w-4xl space-y-4">
        <Link href="/library" className="inline-flex items-center gap-1.5 text-xs text-[var(--accent)]">
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Media Library
        </Link>
        <ErrorBanner error={mediaQuery.error} onRetry={() => mediaQuery.refetch()} />
      </div>
    );
  }

  if (deleteNote) {
    return (
      <div className="mx-auto max-w-2xl space-y-4">
        <Panel className="p-6 text-sm space-y-3">
          <div className="flex items-center gap-2 font-semibold text-[var(--success)]">
            <CheckCircle2 className="h-4 w-4" />
            Asset Deleted Safely
          </div>
          <p className="text-xs text-[var(--text-secondary)]">{deleteNote}</p>
          <div className="flex gap-2">
            <Button size="sm" variant="primary" onClick={() => router.push("/indexes")}>
              Sync Stale Indexes →
            </Button>
            <Button size="sm" variant="secondary" onClick={() => router.push("/library")}>
              Return to Library
            </Button>
          </div>
        </Panel>
      </div>
    );
  }

  const asset = mediaQuery.data!;
  const procStatus = statusQuery.data;
  const regions = regionsQuery.data?.items ?? [];
  const overlayRegions = regions.map((r) => ({
    id: r.id,
    class_label: r.class_label,
    confidence: r.confidence,
    bbox_xyxy: r.bbox_xyxy,
  }));

  const handleAddCaption = (ev: React.FormEvent) => {
    ev.preventDefault();
    const parsed = createCaptionSchema.safeParse({ caption: captionText });
    if (!parsed.success) {
      setCaptionError(parsed.error.issues[0]?.message ?? "Invalid caption.");
      return;
    }
    captionMutation.mutate(parsed.data.caption);
  };

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          <Link
            href="/library"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            aria-label="Back to media library"
          >
            <ArrowLeft className="h-4 w-4" />
          </Link>
          <div className="min-w-0">
            <h2 className="truncate text-base font-semibold text-[var(--text-primary)]">
              {asset.original_filename}
            </h2>
            <p className="font-mono text-[11px] text-[var(--text-muted)]">
              {asset.id} · {asset.width}×{asset.height} · {formatBytes(asset.file_size_bytes)}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Link
            href={`/?refMediaId=${encodeURIComponent(asset.id)}`}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--border-strong)]"
          >
            <SearchCheck className="h-3.5 w-3.5" />
            Search Similar
          </Link>
          <ProcessMediaDialog
            mediaId={asset.id}
            mediaType={asset.media_type}
            filename={asset.original_filename}
            onStarted={() => {
              void queryClient.invalidateQueries({ queryKey: ["media", mediaId, "status"] });
              void queryClient.invalidateQueries({ queryKey: ["jobs"] });
            }}
          />

          <Dialog open={deleteDialogOpen} onOpenChange={setDeleteDialogOpen}>
            <DialogTrigger asChild>
              <Button size="sm" variant="danger">
                <Trash2 className="h-3.5 w-3.5" />
                Delete
              </Button>
            </DialogTrigger>
            <DialogContent
              title="Permanently Delete Media Asset?"
              description="This deletes the file, embeddings, regions, video frames, and removes vector index entries on next index sync."
            >
              <div className="space-y-4 text-xs">
                <p className="text-[var(--text-secondary)]">
                  Target: <strong className="text-[var(--text-primary)]">{asset.original_filename}</strong>
                </p>
                {deleteMutation.isError ? <ErrorBanner error={deleteMutation.error} /> : null}
                <div className="flex justify-end gap-2">
                  <Button variant="secondary" onClick={() => setDeleteDialogOpen(false)}>
                    Cancel
                  </Button>
                  <Button
                    variant="danger"
                    disabled={deleteMutation.isPending}
                    onClick={() => deleteMutation.mutate()}
                  >
                    {deleteMutation.isPending ? "Deleting..." : "Confirm Permanent Delete"}
                  </Button>
                </div>
              </div>
            </DialogContent>
          </Dialog>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left Media Viewer */}
        <div className="space-y-4 lg:col-span-7">
          <Panel className="p-4">
            {isVideo ? (
              <div className="space-y-4">
                <VideoTimestampPlayer
                  src={resolveMediaUrl(asset.content_url)}
                  posterUrl={resolveMediaUrl(asset.thumbnail_url)}
                  targetSeekMs={seekMs}
                  onClearSeek={() => setSeekMs(null)}
                  title={asset.original_filename}
                />

                {videoSegmentsQuery.data?.items && videoSegmentsQuery.data.items.length > 0 ? (
                  <div>
                    <p className="mb-1.5 text-xs font-medium text-[var(--text-secondary)]">
                      Temporal Segments ({videoSegmentsQuery.data.items.length})
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {videoSegmentsQuery.data.items.map((s) => (
                        <button
                          key={s.id}
                          type="button"
                          onClick={() => setSeekMs(s.start_timestamp_ms)}
                          className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] px-2 py-1 font-mono text-[11px] text-[var(--text-secondary)] hover:border-[var(--accent)] hover:text-[var(--text-primary)] cursor-pointer"
                        >
                          #{s.segment_index} · {formatDurationMs(s.start_timestamp_ms)}–
                          {formatDurationMs(s.end_timestamp_ms)}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : null}

                {videoFramesQuery.data?.items && videoFramesQuery.data.items.length > 0 ? (
                  <div>
                    <p className="mb-1.5 text-xs font-medium text-[var(--text-secondary)]">
                      Sampled Keyframes ({videoFramesQuery.data.items.length})
                    </p>
                    <div className="grid grid-cols-3 gap-2 sm:grid-cols-5">
                      {videoFramesQuery.data.items.map((fr) => (
                        <button
                          key={fr.id}
                          type="button"
                          onClick={() => setSeekMs(fr.timestamp_ms)}
                          className="overflow-hidden rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] text-left hover:border-[var(--accent)] cursor-pointer"
                        >
                          {fr.thumbnail_url ? (
                            <img
                              src={resolveMediaUrl(fr.thumbnail_url)}
                              alt={`Frame ${fr.frame_number}`}
                              className="aspect-video w-full object-cover"
                            />
                          ) : null}
                          <span className="block px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)] tabular-nums">
                            {formatDurationMs(fr.timestamp_ms)}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>
            ) : (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-medium text-[var(--text-secondary)]">
                    Canonical Orientation View ({asset.width}×{asset.height})
                  </span>
                  <div className="flex items-center gap-2">
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={detectMutation.isPending}
                      onClick={() => detectMutation.mutate()}
                    >
                      <Box className="h-3.5 w-3.5" />
                      {detectMutation.isPending ? "Detecting..." : "Run Object Detection"}
                    </Button>
                    {overlayRegions.length > 0 ? (
                      <Button size="sm" variant="ghost" onClick={() => setShowBoxes((v) => !v)}>
                        {showBoxes ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                        {showBoxes ? "Hide Boxes" : "Show Boxes"}
                      </Button>
                    ) : null}
                  </div>
                </div>

                {detectMutation.isError ? <ErrorBanner error={detectMutation.error} /> : null}

                <BoundingBoxOverlay
                  imageUrl={resolveMediaUrl(asset.content_url)}
                  alt={asset.original_filename}
                  sourceWidth={asset.width}
                  sourceHeight={asset.height}
                  regions={overlayRegions}
                  selectedRegionId={selectedRegionId}
                  showBoxes={showBoxes}
                  onSelectRegion={(r) => setSelectedRegionId(r.id)}
                />

                {regions.length > 0 ? (
                  <div className="space-y-2 pt-1">
                    <p className="text-xs font-medium text-[var(--text-secondary)]">
                      Detected Regions ({regions.length})
                    </p>
                    <div className="grid gap-1.5 sm:grid-cols-2">
                      {regions.map((r) => (
                        <button
                          key={r.id}
                          type="button"
                          onClick={() => setSelectedRegionId(r.id)}
                          className={`flex items-center justify-between rounded border px-2.5 py-1.5 text-left text-xs cursor-pointer ${
                            selectedRegionId === r.id
                              ? "border-[var(--success)] bg-[var(--success-muted)] text-[var(--success)]"
                              : "border-[var(--border-subtle)] bg-[var(--bg-app)] text-[var(--text-primary)]"
                          }`}
                        >
                          <span className="font-medium">{r.class_label}</span>
                          <span className="font-mono text-[11px] tabular-nums">
                            {r.confidence != null ? `conf ${r.confidence.toFixed(2)}` : "manual"}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>
            )}
          </Panel>
        </div>

        {/* Right Metadata, AI Processing Readiness & Captions */}
        <div className="space-y-4 lg:col-span-5">
          <Panel className="p-4 space-y-3">
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              AI Readiness &amp; Indexing Status
            </h3>
            {procStatus ? (
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-2">
                  <span className="block text-[10px] text-[var(--text-muted)]">Embeddings</span>
                  <StatusPill tone={procStatus.embedding_ready ? "success" : "warning"}>
                    {procStatus.embedding_ready ? `Ready (${procStatus.embedding_count})` : "Not generated"}
                  </StatusPill>
                </div>
                <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-2">
                  <span className="block text-[10px] text-[var(--text-muted)]">Lexical FTS5</span>
                  <StatusPill tone={procStatus.lexical_indexed ? "success" : "neutral"}>
                    {procStatus.lexical_indexed ? "Indexed" : "Pending sync"}
                  </StatusPill>
                </div>
                {!isVideo ? (
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-2">
                    <span className="block text-[10px] text-[var(--text-muted)]">Object Regions</span>
                    <StatusPill tone={procStatus.detection_ready ? "success" : "neutral"}>
                      {procStatus.detection_ready ? `${procStatus.region_count} regions` : "Not run"}
                    </StatusPill>
                  </div>
                ) : (
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-2">
                    <span className="block text-[10px] text-[var(--text-muted)]">Frames / Segments</span>
                    <span className="font-mono text-xs tabular-nums">
                      {procStatus.video_frame_count} / {procStatus.video_segment_count}
                    </span>
                  </div>
                )}
                <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-2">
                  <span className="block text-[10px] text-[var(--text-muted)]">Indexed Domains</span>
                  <span className="font-mono text-[11px] text-[var(--text-primary)]">
                    {procStatus.indexed_domains.length > 0
                      ? procStatus.indexed_domains.join(", ")
                      : "None yet"}
                  </span>
                </div>
              </div>
            ) : (
              <SkeletonBlock className="h-24" />
            )}
          </Panel>

          <Panel className="p-4 space-y-3">
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Captions &amp; Searchable Descriptions ({asset.captions.length})
            </h3>
            <form onSubmit={handleAddCaption} className="flex gap-2">
              <Input
                value={captionText}
                onChange={(e) => setCaptionText(e.target.value)}
                placeholder="Add human-verified caption or tag..."
                className="text-xs"
              />
              <Button size="sm" type="submit" disabled={captionMutation.isPending}>
                Add
              </Button>
            </form>
            {captionError ? <p className="text-xs text-[var(--error)]">{captionError}</p> : null}
            {captionMutation.isError ? <ErrorBanner error={captionMutation.error} /> : null}
            {asset.captions.length === 0 ? (
              <p className="text-xs text-[var(--text-muted)]">No captions recorded yet.</p>
            ) : (
              <ul className="space-y-1.5">
                {asset.captions.map((c) => (
                  <li
                    key={c.id}
                    className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] px-2.5 py-2 text-xs"
                  >
                    <p className="text-[var(--text-primary)]">{c.caption}</p>
                    <span className="font-mono text-[10px] text-[var(--text-muted)]">
                      {c.source} · {c.language}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Panel>

          <Panel className="p-4 space-y-2 text-xs">
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">File Provenance</h3>
            <dl className="grid grid-cols-2 gap-y-1.5 text-[11px]">
              <dt className="text-[var(--text-muted)]">MIME</dt>
              <dd className="font-mono text-[var(--text-primary)]">{asset.mime_type}</dd>
              <dt className="text-[var(--text-muted)]">SHA-256</dt>
              <dd className="truncate font-mono text-[var(--text-secondary)]" title={asset.sha256_hash}>
                {asset.sha256_hash}
              </dd>
              <dt className="text-[var(--text-muted)]">Created</dt>
              <dd>{formatUtcDate(asset.created_at)}</dd>
              {videoMetaQuery.data?.video_metadata ? (
                <>
                  <dt className="text-[var(--text-muted)]">Codec / Container</dt>
                  <dd className="font-mono">
                    {videoMetaQuery.data.video_metadata.video_codec} /{" "}
                    {videoMetaQuery.data.video_metadata.container_format}
                  </dd>
                  <dt className="text-[var(--text-muted)]">FPS / Audio</dt>
                  <dd className="font-mono">
                    {formatFrameRate(videoMetaQuery.data.video_metadata.average_frame_rate)} fps ·{" "}
                    {videoMetaQuery.data.video_metadata.has_audio ? "audio" : "silent"}
                  </dd>
                </>
              ) : null}
            </dl>
          </Panel>
        </div>
      </div>
    </div>
  );
}

