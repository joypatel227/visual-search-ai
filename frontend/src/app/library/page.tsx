"use client";

import * as React from "react";
import Link from "next/link";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ChevronLeft,
  ChevronRight,
  Film,
  Images as ImagesIcon,
  LayoutGrid,
  List,
  Search,
} from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { resolveMediaUrl } from "@/lib/api/client";
import {
  formatBytes,
  formatDurationMs,
  formatUtcDate,
} from "@/lib/formatting/format";
import { UploadModal } from "@/components/media/UploadModal";
import { Button, Input, Panel, Select, StatusPill } from "@/components/ui/primitives";
import { EmptyState, ErrorBanner, SkeletonBlock } from "@/components/ui/states";
import type { MediaAssetOut } from "@/types/api";

const PAGE_SIZE = 24;

function statusTone(status: string): "success" | "warning" | "error" | "neutral" {
  switch (status) {
    case "ready":
      return "success";
    case "pending":
    case "processing":
      return "warning";
    case "failed":
      return "error";
    default:
      return "neutral";
  }
}

export default function MediaLibraryPage() {
  const queryClient = useQueryClient();
  const [searchInput, setSearchInput] = React.useState("");
  const [appliedSearch, setAppliedSearch] = React.useState("");
  const [mediaType, setMediaType] = React.useState("");
  const [processingStatus, setProcessingStatus] = React.useState("");
  const [datasetId, setDatasetId] = React.useState("");
  const [sortBy, setSortBy] = React.useState("created_at");
  const [sortOrder, setSortOrder] = React.useState<"asc" | "desc">("desc");
  const [offset, setOffset] = React.useState(0);
  const [viewMode, setViewMode] = React.useState<"grid" | "list">("grid");

  const mediaQuery = useQuery({
    queryKey: [
      "media",
      "list",
      {
        limit: PAGE_SIZE,
        offset,
        mediaType,
        processingStatus,
        datasetId,
        appliedSearch,
        sortBy,
        sortOrder,
      },
    ],
    queryFn: () =>
      api.listMedia({
        limit: PAGE_SIZE,
        offset,
        media_type: mediaType || null,
        processing_status: processingStatus || null,
        dataset_id: datasetId || null,
        search: appliedSearch || null,
        sort_by: sortBy,
        sort_order: sortOrder,
      }),
  });

  const datasetsQuery = useQuery({
    queryKey: ["datasets", "list"],
    queryFn: () => api.listDatasets(100, 0),
  });

  const items = mediaQuery.data?.items ?? [];
  const total = mediaQuery.data?.total ?? 0;
  const hasMore = mediaQuery.data?.has_more ?? false;

  const refreshLibrary = () => {
    void queryClient.invalidateQueries({ queryKey: ["media"] });
    void queryClient.invalidateQueries({ queryKey: ["datasets"] });
  };

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-[var(--text-primary)]">Media Library</h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Manage local images and videos. File ingestion validates &amp; deduplicates assets; run processing to generate CLIP embeddings, detections, and searchable indexes.
          </p>
        </div>
        <UploadModal datasets={datasetsQuery.data?.items ?? []} onUploaded={refreshLibrary} />
      </div>

      {/* Filters Bar */}
      <Panel className="p-3">
        <form
          onSubmit={(ev) => {
            ev.preventDefault();
            setOffset(0);
            setAppliedSearch(searchInput.trim());
          }}
          className="flex flex-wrap items-center gap-2.5"
        >
          <div className="relative min-w-[200px] flex-1">
            <Search className="pointer-events-none absolute top-2.5 left-3 h-4 w-4 text-[var(--text-muted)]" />
            <Input
              aria-label="Filter library by filename"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              placeholder="Search filename..."
              className="pl-9 text-xs"
            />
          </div>

          <Select
            aria-label="Filter by media type"
            value={mediaType}
            onChange={(e) => {
              setOffset(0);
              setMediaType(e.target.value);
            }}
            className="text-xs"
          >
            <option value="">All media types</option>
            <option value="image">Images</option>
            <option value="video">Videos</option>
          </Select>

          <Select
            aria-label="Filter by file processing status"
            value={processingStatus}
            onChange={(e) => {
              setOffset(0);
              setProcessingStatus(e.target.value);
            }}
            className="text-xs"
          >
            <option value="">All statuses</option>
            <option value="ready">Ready</option>
            <option value="pending">Pending</option>
            <option value="processing">Processing</option>
            <option value="failed">Failed</option>
          </Select>

          <Select
            aria-label="Filter by dataset"
            value={datasetId}
            onChange={(e) => {
              setOffset(0);
              setDatasetId(e.target.value);
            }}
            className="max-w-[180px] text-xs"
          >
            <option value="">All datasets</option>
            {(datasetsQuery.data?.items ?? []).map((ds) => (
              <option key={ds.id} value={ds.id}>
                {ds.name}
              </option>
            ))}
          </Select>

          <Select
            aria-label="Sort by field"
            value={`${sortBy}:${sortOrder}`}
            onChange={(e) => {
              const [field, ord] = e.target.value.split(":");
              setOffset(0);
              setSortBy(field || "created_at");
              setSortOrder((ord as "asc" | "desc") || "desc");
            }}
            className="text-xs"
          >
            <option value="created_at:desc">Newest first</option>
            <option value="created_at:asc">Oldest first</option>
            <option value="original_filename:asc">Filename A–Z</option>
            <option value="file_size_bytes:desc">Largest file size</option>
            <option value="width:desc">Widest resolution</option>
          </Select>

          <Button type="submit" size="sm" variant="secondary">
            Filter
          </Button>

          <div className="ml-auto inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-app)] p-0.5">
            <button
              type="button"
              aria-label="Grid layout"
              onClick={() => setViewMode("grid")}
              className={`rounded p-1 cursor-pointer ${
                viewMode === "grid"
                  ? "bg-[var(--bg-elevated)] text-[var(--text-primary)]"
                  : "text-[var(--text-muted)]"
              }`}
            >
              <LayoutGrid className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              aria-label="List layout"
              onClick={() => setViewMode("list")}
              className={`rounded p-1 cursor-pointer ${
                viewMode === "list"
                  ? "bg-[var(--bg-elevated)] text-[var(--text-primary)]"
                  : "text-[var(--text-muted)]"
              }`}
            >
              <List className="h-3.5 w-3.5" />
            </button>
          </div>
        </form>
      </Panel>

      {mediaQuery.isError ? (
        <ErrorBanner error={mediaQuery.error} onRetry={() => mediaQuery.refetch()} />
      ) : null}

      {mediaQuery.isLoading ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {Array.from({ length: 8 }).map((_, i) => (
            <SkeletonBlock key={i} className="h-52" />
          ))}
        </div>
      ) : items.length === 0 ? (
        <EmptyState
          icon={ImagesIcon}
          title="No media assets found"
          description={
            appliedSearch || mediaType || processingStatus || datasetId
              ? "No ingested assets match your active library filters."
              : "Upload local JPEG, PNG, WebP images or MP4/MOV/WebM/MKV videos to start indexing."
          }
          actionLabel={
            appliedSearch || mediaType || processingStatus || datasetId
              ? "Clear filters"
              : undefined
          }
          onAction={() => {
            setSearchInput("");
            setAppliedSearch("");
            setMediaType("");
            setProcessingStatus("");
            setDatasetId("");
            setOffset(0);
          }}
        />
      ) : (
        <>
          <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
            <span className="tabular-nums">
              Showing {offset + 1}–{offset + items.length} of {total} assets
            </span>
          </div>

          {viewMode === "grid" ? (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
              {items.map((asset: MediaAssetOut) => {
                const thumb = asset.thumbnail_url
                  ? resolveMediaUrl(asset.thumbnail_url)
                  : null;
                return (
                  <Link
                    key={asset.id}
                    href={`/library/${asset.id}`}
                    className="group overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] transition-colors hover:border-[var(--border-strong)]"
                  >
                    <div className="relative aspect-[16/10] w-full overflow-hidden border-b border-[var(--border-subtle)] bg-[#0b0c0e]">
                      {thumb ? (
                        <img
                          src={thumb}
                          alt={asset.original_filename}
                          loading="lazy"
                          decoding="async"
                          className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                        />
                      ) : (
                        <div className="flex h-full items-center justify-center text-xs text-[var(--text-muted)]">
                          No thumbnail
                        </div>
                      )}
                      <div className="absolute top-2 left-2 flex items-center gap-1.5 rounded bg-[#101114]/80 p-0.5 backdrop-blur-xs">
                        <StatusPill tone={statusTone(asset.processing_status)}>
                          {asset.processing_status}
                        </StatusPill>
                      </div>
                      {asset.media_type === "video" ? (
                        <span className="absolute right-2 bottom-2 inline-flex items-center gap-1 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] text-white tabular-nums">
                          <Film className="h-3 w-3" />
                          {formatDurationMs(asset.duration_ms)}
                        </span>
                      ) : null}
                    </div>
                    <div className="space-y-1 p-3">
                      <p className="truncate text-xs font-medium text-[var(--text-primary)]">
                        {asset.original_filename}
                      </p>
                      <p className="font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
                        {asset.width}×{asset.height} · {formatBytes(asset.file_size_bytes)}
                      </p>
                    </div>
                  </Link>
                );
              })}
            </div>
          ) : (
            <Panel className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-sidebar)] text-[11px] text-[var(--text-muted)] uppercase">
                  <tr>
                    <th className="px-3 py-2.5">Asset</th>
                    <th className="px-3 py-2.5">Type</th>
                    <th className="px-3 py-2.5">Dimensions</th>
                    <th className="px-3 py-2.5">Size</th>
                    <th className="px-3 py-2.5">File Status</th>
                    <th className="px-3 py-2.5">Created</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {items.map((asset) => (
                    <tr key={asset.id} className="hover:bg-[var(--bg-elevated)]/40">
                      <td className="px-3 py-2">
                        <Link
                          href={`/library/${asset.id}`}
                          className="font-medium text-[var(--text-primary)] hover:text-[var(--accent)]"
                        >
                          {asset.original_filename}
                        </Link>
                      </td>
                      <td className="px-3 py-2 font-mono">{asset.media_type}</td>
                      <td className="px-3 py-2 font-mono tabular-nums">
                        {asset.width}×{asset.height}
                      </td>
                      <td className="px-3 py-2 font-mono tabular-nums">
                        {formatBytes(asset.file_size_bytes)}
                      </td>
                      <td className="px-3 py-2">
                        <StatusPill tone={statusTone(asset.processing_status)}>
                          {asset.processing_status}
                        </StatusPill>
                      </td>
                      <td className="px-3 py-2 text-[var(--text-secondary)]">
                        {formatUtcDate(asset.created_at)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Panel>
          )}

          {/* Pagination Controls */}
          <div className="flex items-center justify-end gap-2">
            <Button
              size="sm"
              variant="secondary"
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Previous
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!hasMore}
              onClick={() => setOffset(offset + PAGE_SIZE)}
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </Button>
          </div>
        </>
      )}
    </div>
  );
}

