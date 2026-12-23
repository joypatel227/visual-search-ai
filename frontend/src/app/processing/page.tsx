"use client";

import * as React from "react";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Activity, RefreshCw, RotateCw, Square } from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { formatDurationMs, formatUtcDate } from "@/lib/formatting/format";
import { getJobPollIntervalMs, isJobActive } from "@/hooks/useAdaptivePolling";
import { Button, Panel, Select, StatusPill } from "@/components/ui/primitives";
import { EmptyState, ErrorBanner, SkeletonBlock } from "@/components/ui/states";
import type { JobStatusType, ProcessingJobOut } from "@/types/api";

const RETRYABLE: ReadonlySet<JobStatusType> = new Set([
  "failed",
  "cancelled",
  "interrupted",
  "completed_with_errors",
]);

function jobTone(status: JobStatusType): "success" | "accent" | "warning" | "error" | "neutral" {
  switch (status) {
    case "completed":
      return "success";
    case "running":
    case "queued":
      return "accent";
    case "cancel_requested":
    case "interrupted":
    case "completed_with_errors":
      return "warning";
    case "failed":
      return "error";
    default:
      return "neutral";
  }
}

export default function ProcessingJobsPage() {
  const queryClient = useQueryClient();
  const [statusFilter, setStatusFilter] = React.useState("");
  const [nowMs, setNowMs] = React.useState(() => Date.now());

  const jobsQuery = useQuery({
    queryKey: ["jobs", "list", statusFilter],
    queryFn: () => api.listJobs({ status: statusFilter || undefined, limit: 100, offset: 0 }),
    refetchInterval: (query) => {
      const data = query.state.data;
      const anyActive = Boolean(data?.items.some((j) => isJobActive(j.status)));
      return getJobPollIntervalMs(anyActive || (data?.active_job_count ?? 0) > 0);
    },
  });

  const activeCount = jobsQuery.data?.active_job_count ?? 0;

  React.useEffect(() => {
    if (activeCount === 0) return;
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [activeCount]);

  const cancelMutation = useMutation({
    mutationFn: (jobId: string) => api.cancelJob(jobId),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const retryMutation = useMutation({
    mutationFn: (jobId: string) => api.retryJob(jobId),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const items = jobsQuery.data?.items ?? [];

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-[var(--text-primary)]">Processing Jobs</h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Persistent SQLite-backed worker queue ({jobsQuery.data?.worker_max_concurrency ?? 1}{" "}
            worker concurrency). Polling automatically stops once all active jobs reach terminal states. Cancellation stops cleanly at stage boundaries.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <StatusPill tone={activeCount > 0 ? "accent" : "neutral"}>
            {activeCount} active
          </StatusPill>
          <Select
            aria-label="Filter jobs by status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="text-xs"
          >
            <option value="">All statuses</option>
            <option value="queued">Queued</option>
            <option value="running">Running</option>
            <option value="cancel_requested">Cancel requested</option>
            <option value="completed">Completed</option>
            <option value="completed_with_errors">Completed with errors</option>
            <option value="failed">Failed</option>
            <option value="cancelled">Cancelled</option>
            <option value="interrupted">Interrupted</option>
          </Select>
          <Button size="sm" variant="secondary" onClick={() => jobsQuery.refetch()}>
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </Button>
        </div>
      </div>

      {jobsQuery.isError ? (
        <ErrorBanner error={jobsQuery.error} onRetry={() => jobsQuery.refetch()} />
      ) : null}
      {cancelMutation.isError ? <ErrorBanner error={cancelMutation.error} /> : null}
      {retryMutation.isError ? <ErrorBanner error={retryMutation.error} /> : null}

      {jobsQuery.isLoading ? (
        <div className="space-y-3">
          {Array.from({ length: 3 }).map((_, i) => (
            <SkeletonBlock key={i} className="h-24" />
          ))}
        </div>
      ) : items.length === 0 ? (
        <EmptyState
          icon={Activity}
          title="No background processing jobs recorded"
          description="Submit image, detection, video, or dataset processing from the Media Library or Datasets pages to monitor stage execution here."
        />
      ) : (
        <div className="space-y-3">
          {items.map((job: ProcessingJobOut) => {
            const active = isJobActive(job.status);
            const elapsedMs =
              job.started_at && job.completed_at
                ? new Date(job.completed_at).getTime() - new Date(job.started_at).getTime()
                : job.started_at
                  ? nowMs - new Date(job.started_at).getTime()
                  : null;

            return (
              <Panel key={job.id} className="p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-[var(--text-primary)]">
                        {job.job_type.replaceAll("_", " ")}
                      </span>
                      <StatusPill tone={jobTone(job.status)}>{job.status}</StatusPill>
                      {job.current_stage ? (
                        <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                          stage: {job.current_stage}
                        </span>
                      ) : null}
                    </div>
                    <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-[var(--text-muted)]">
                      <span>id: {job.id.slice(0, 8)}</span>
                      {job.media_asset_id ? (
                        <Link
                          href={`/library/${job.media_asset_id}`}
                          className="text-[var(--accent)] hover:underline"
                        >
                          media: {job.media_asset_id.slice(0, 8)}
                        </Link>
                      ) : null}
                      {job.dataset_id ? (
                        <Link
                          href={`/datasets/${job.dataset_id}`}
                          className="text-[var(--accent)] hover:underline"
                        >
                          dataset: {job.dataset_id.slice(0, 8)}
                        </Link>
                      ) : null}
                      {job.parent_job_id ? (
                        <span>retry of: {job.parent_job_id.slice(0, 8)}</span>
                      ) : null}
                    </div>
                  </div>

                  <div className="flex items-center gap-2">
                    {active && job.status !== "cancel_requested" ? (
                      <Button
                        size="sm"
                        variant="danger"
                        disabled={cancelMutation.isPending}
                        onClick={() => cancelMutation.mutate(job.id)}
                      >
                        <Square className="h-3 w-3" />
                        Cancel
                      </Button>
                    ) : null}
                    {RETRYABLE.has(job.status) ? (
                      <Button
                        size="sm"
                        variant="secondary"
                        disabled={retryMutation.isPending}
                        onClick={() => retryMutation.mutate(job.id)}
                      >
                        <RotateCw className="h-3 w-3" />
                        Retry
                      </Button>
                    ) : null}
                  </div>
                </div>

                {/* Progress Bar (reflects backend stage % only — never fabricated) */}
                <div className="mt-3 space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-secondary)]">
                    <span className="font-mono tabular-nums">
                      Items: {job.processed_items}/{job.total_items} (ok {job.successful_items} ·
                      fail {job.failed_items} · skip {job.skipped_items})
                    </span>
                    <span className="font-mono tabular-nums">
                      {Math.round(job.progress_percent)}%
                      {elapsedMs != null && elapsedMs >= 0
                        ? ` · ${formatDurationMs(elapsedMs)}`
                        : ""}
                    </span>
                  </div>
                  <div
                    role="progressbar"
                    aria-valuenow={Math.round(job.progress_percent)}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    className="h-1.5 w-full overflow-hidden rounded bg-[var(--bg-app)]"
                  >
                    <div
                      className={`h-full transition-[width] duration-200 ${
                        job.status === "failed"
                          ? "bg-[var(--error)]"
                          : job.status === "completed"
                            ? "bg-[var(--success)]"
                            : "bg-[var(--accent)]"
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, job.progress_percent))}%` }}
                    />
                  </div>
                </div>

                {job.error_summary ? (
                  <pre className="mt-2.5 max-h-24 overflow-auto rounded border border-[var(--error)]/30 bg-[var(--error-muted)] p-2 font-mono text-[11px] text-[var(--error)]">
                    {job.error_summary}
                  </pre>
                ) : null}

                <p className="mt-2 text-[10px] text-[var(--text-muted)]">
                  Created {formatUtcDate(job.created_at)}
                  {job.completed_at ? ` · Completed ${formatUtcDate(job.completed_at)}` : ""}
                </p>
              </Panel>
            );
          })}
        </div>
      )}
    </div>
  );
}

