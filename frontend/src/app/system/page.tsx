"use client";

import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { formatBytes } from "@/lib/formatting/format";
import { Button, Panel, StatusPill } from "@/components/ui/primitives";
import { ErrorBanner, SkeletonBlock } from "@/components/ui/states";

export default function SystemPage() {
  const sysQuery = useQuery({
    queryKey: ["system", "info"],
    queryFn: ({ signal }) => api.getSystemInfo(signal),
    refetchInterval: 15_000,
  });

  const dashQuery = useQuery({
    queryKey: ["dashboard", "summary"],
    queryFn: ({ signal }) => api.getDashboardSummary(signal),
    refetchInterval: 15_000,
  });

  const sys = sysQuery.data;
  const dash = dashQuery.data;

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-[var(--text-primary)]">
            Local System &amp; Telemetry
          </h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Lightweight host diagnostics, hardware resources, database status, storage footprint, and queue health. Inspecting this page never loads neural model weights into memory.
          </p>
        </div>
        <Button
          size="sm"
          variant="secondary"
          onClick={() => {
            void sysQuery.refetch();
            void dashQuery.refetch();
          }}
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </Button>
      </div>

      {sysQuery.isError ? <ErrorBanner error={sysQuery.error} onRetry={() => sysQuery.refetch()} /> : null}
      {dashQuery.isError ? <ErrorBanner error={dashQuery.error} /> : null}

      {sysQuery.isLoading ? (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {Array.from({ length: 6 }).map((_, i) => (
            <SkeletonBlock key={i} className="h-40" />
          ))}
        </div>
      ) : sys ? (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          <Panel className="p-4 space-y-2 text-xs">
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Application &amp; Server
            </h3>
            <dl className="grid grid-cols-2 gap-y-1.5">
              <dt className="text-[var(--text-muted)]">App / Version</dt>
              <dd className="font-mono">
                {sys.application.name} v{sys.application.version}
              </dd>
              <dt className="text-[var(--text-muted)]">Environment</dt>
              <dd className="font-mono">{sys.application.environment}</dd>
              <dt className="text-[var(--text-muted)]">Bind Target</dt>
              <dd className="font-mono">
                {sys.server.host}:{sys.server.port} (local={String(sys.server.local_bind_only)})
              </dd>
              <dt className="text-[var(--text-muted)]">SQLite DB</dt>
              <dd>
                <StatusPill
                  tone={
                    sys.storage.database_connected && sys.storage.foreign_keys_enabled
                      ? "success"
                      : "error"
                  }
                >
                  {sys.storage.database_connected ? "Connected (FK ON)" : "Disconnected"}
                </StatusPill>
              </dd>
            </dl>
          </Panel>

          <Panel className="p-4 space-y-2 text-xs">
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              CPU, RAM &amp; Hardware
            </h3>
            <dl className="grid grid-cols-2 gap-y-1.5">
              <dt className="text-[var(--text-muted)]">OS / Arch</dt>
              <dd className="font-mono">
                {sys.hardware.os_name} {sys.hardware.architecture}
              </dd>
              <dt className="text-[var(--text-muted)]">CPU</dt>
              <dd className="truncate" title={sys.hardware.cpu_model ?? ""}>
                {sys.hardware.cpu_model ?? "Unknown"} ({sys.hardware.cpu_physical_cores}C/
                {sys.hardware.cpu_logical_cores}T)
              </dd>
              <dt className="text-[var(--text-muted)]">System RAM</dt>
              <dd className="font-mono tabular-nums">
                {sys.hardware.memory_available_gb?.toFixed(2) ?? "—"} /{" "}
                {sys.hardware.memory_total_gb?.toFixed(2) ?? "—"} GiB free
              </dd>
              <dt className="text-[var(--text-muted)]">Physical GPU</dt>
              <dd className="truncate">
                {sys.hardware.gpus[0]?.name ?? "None detected"}
              </dd>
            </dl>
          </Panel>

          <Panel className="p-4 space-y-2 text-xs">
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              AI Runtime &amp; Capabilities
            </h3>
            <dl className="grid grid-cols-2 gap-y-1.5">
              <dt className="text-[var(--text-muted)]">PyTorch</dt>
              <dd className="font-mono">{sys.execution.pytorch_version ?? "Not installed"}</dd>
              <dt className="text-[var(--text-muted)]">CUDA Runtime</dt>
              <dd>
                <StatusPill tone={sys.execution.cuda_toolkit_available ? "success" : "warning"}>
                  {sys.execution.cuda_toolkit_available ? "Available" : "CPU-only build"}
                </StatusPill>
              </dd>
              <dt className="text-[var(--text-muted)]">Selected Device</dt>
              <dd className="font-mono">{sys.execution.selected_device}</dd>
              <dt className="text-[var(--text-muted)]">FAISS CPU</dt>
              <dd>
                <StatusPill tone={dash?.indexes.faiss_available ? "success" : "warning"}>
                  {dash?.indexes.faiss_available ? "Active" : "Unavailable (NumPy active)"}
                </StatusPill>
              </dd>
            </dl>
          </Panel>

          {dash ? (
            <>
              <Panel className="p-4 space-y-2 text-xs">
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  Indexed Corpus Summary
                </h3>
                <dl className="grid grid-cols-2 gap-y-1.5 font-mono tabular-nums">
                  <dt className="font-sans text-[var(--text-muted)]">Media (Img / Vid)</dt>
                  <dd>
                    {dash.media.total_images} / {dash.media.total_videos}
                  </dd>
                  <dt className="font-sans text-[var(--text-muted)]">Detected Regions</dt>
                  <dd>{dash.media.total_detected_regions}</dd>
                  <dt className="font-sans text-[var(--text-muted)]">Video Frames / Segs</dt>
                  <dd>
                    {dash.media.total_video_frames} / {dash.media.total_video_segments}
                  </dd>
                  <dt className="font-sans text-[var(--text-muted)]">Lexical FTS5 Docs</dt>
                  <dd>{dash.indexes.lexical_documents}</dd>
                </dl>
              </Panel>

              <Panel className="p-4 space-y-2 text-xs">
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  Worker Queue &amp; Model Readiness
                </h3>
                <dl className="grid grid-cols-2 gap-y-1.5 font-mono tabular-nums">
                  <dt className="font-sans text-[var(--text-muted)]">Worker Concurrency</dt>
                  <dd>
                    max {sys.worker?.max_workers ?? 1} · queue cap{" "}
                    {sys.worker?.max_queue_size ?? 32}
                  </dd>
                  <dt className="font-sans text-[var(--text-muted)]">Active / Total Jobs</dt>
                  <dd>
                    {dash.jobs.active_jobs} / {dash.jobs.total_jobs}
                  </dd>
                  <dt className="font-sans text-[var(--text-muted)]">CLIP Offline Ready</dt>
                  <dd>{String(dash.models.default_model_artifacts_available)}</dd>
                  <dt className="font-sans text-[var(--text-muted)]">RT-DETR Offline Ready</dt>
                  <dd>{String(dash.models.default_detector_artifacts_available)}</dd>
                </dl>
              </Panel>

              <Panel className="p-4 space-y-2 text-xs">
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  Local Storage Footprint
                </h3>
                <dl className="grid grid-cols-2 gap-y-1.5 font-mono tabular-nums">
                  <dt className="font-sans text-[var(--text-muted)]">Original Media</dt>
                  <dd>{formatBytes(dash.storage_usage_bytes.media_original_bytes)}</dd>
                  <dt className="font-sans text-[var(--text-muted)]">Thumbnails</dt>
                  <dd>{formatBytes(dash.storage_usage_bytes.thumbnails_bytes)}</dd>
                  <dt className="font-sans text-[var(--text-muted)]">Embeddings + Indexes</dt>
                  <dd>
                    {formatBytes(
                      dash.storage_usage_bytes.embeddings_bytes +
                        dash.storage_usage_bytes.indexes_bytes,
                    )}
                  </dd>
                  <dt className="font-sans text-[var(--text-muted)]">Cached Models / SQLite</dt>
                  <dd>
                    {formatBytes(dash.storage_usage_bytes.models_bytes)} /{" "}
                    {formatBytes(dash.storage_usage_bytes.database_bytes)}
                  </dd>
                </dl>
              </Panel>
            </>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

