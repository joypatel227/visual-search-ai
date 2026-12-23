"use client";

import * as React from "react";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Ban,
  CheckCircle2,
  Clock,
  Loader2,
  RefreshCw,
  RotateCw,
  Square,
  XCircle,
} from "lucide-react";
import { motion } from "motion/react";
import { api } from "@/lib/api/endpoints";
import { formatDurationMs, formatUtcDate } from "@/lib/formatting/format";
import { getJobPollIntervalMs, isJobActive } from "@/hooks/useAdaptivePolling";
import { Button, StatusPill } from "@/components/ui/primitives";
import { EmptyState, ErrorBanner, SkeletonBlock } from "@/components/ui/states";
import type { JobStatusType, ProcessingJobOut } from "@/types/api";

type JobTab = "all" | "active" | "completed" | "issues";

const RETRYABLE: ReadonlySet<JobStatusType> = new Set([
  "failed",
  "cancelled",
  "interrupted",
  "completed_with_errors",
]);

const ISSUE_STATUSES: ReadonlySet<JobStatusType> = new Set([
  "failed",
  "cancelled",
  "interrupted",
  "completed_with_errors",
]);

const JOB_TYPE_LABELS: Record<string, string> = {
  dataset_processing: "Dataset Processing",
  media_processing: "Media Processing",
  region_embedding_generation: "Object Region Indexing",
  object_detection: "Object Detection",
  video_processing: "Video Processing",
  embedding_generation: "Embedding Generation",
  index_build: "Search Index Build",
  index_sync: "Search Index Sync",
};

function formatJobTitle(jobType: string): string {
  if (JOB_TYPE_LABELS[jobType]) return JOB_TYPE_LABELS[jobType];
  return jobType
    .split("_")
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

function formatStageLabel(stage: string | null | undefined): string | null {
  if (!stage || stage === "completed") return null;
  if (stage === "image_embedding") return "Understanding image";
  if (stage === "object_detection") return "Detecting objects";
  if (stage === "region_embeddings") return "Indexing object regions";
  if (stage === "index_synchronization" || stage === "video_index_synchronization") {
    return "Updating search index";
  }
  if (stage === "video_processing_and_embedding") return "Sampling & indexing video";
  const match = /^dataset_asset_(\d+)_of_(\d+)$/.exec(stage);
  if (match) return `Item ${match[1]} of ${match[2]}`;
  return stage.replaceAll("_", " ");
}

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

function jobStatusLabel(status: JobStatusType): string {
  switch (status) {
    case "queued":
      return "Queued";
    case "running":
      return "Running";
    case "cancel_requested":
      return "Stopping...";
    case "completed":
      return "Completed";
    case "completed_with_errors":
      return "Completed with issues";
    case "failed":
      return "Failed";
    case "cancelled":
      return "Cancelled";
    case "interrupted":
      return "Interrupted";
    default:
      return status;
  }
}

function JobStatusBadgeIcon({ status }: { status: JobStatusType }) {
  switch (status) {
    case "running":
      return (
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--accent-muted)] text-[var(--accent)]">
          <Loader2 className="h-4 w-4 animate-spin" />
        </span>
      );
    case "queued":
      return (
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--accent-muted)] text-[var(--accent)]">
          <Clock className="h-4 w-4" />
        </span>
      );
    case "completed":
      return (
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--success-muted)] text-[var(--success)]">
          <CheckCircle2 className="h-4 w-4" />
        </span>
      );
    case "failed":
      return (
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--error-muted)] text-[var(--error)]">
          <XCircle className="h-4 w-4" />
        </span>
      );
    case "cancelled":
      return (
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--bg-elevated)] text-[var(--text-muted)]">
          <Ban className="h-4 w-4" />
        </span>
      );
    default:
      return (
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--warning-muted)] text-[var(--warning)]">
          <AlertTriangle className="h-4 w-4" />
        </span>
      );
  }
}

function computeProgressPercent(job: ProcessingJobOut): number {
  if (job.status === "completed") return 100;
  if (job.progress_percent > 0) return Math.min(100, Math.round(job.progress_percent));
  if (job.total_items > 0) {
    return Math.min(100, Math.round((job.processed_items / job.total_items) * 100));
  }
  return 0;
}

function formatProgressSummary(job: ProcessingJobOut): string {
  if (isJobActive(job.status)) {
    const stage = formatStageLabel(job.current_stage);
    if (job.total_items > 0) {
      const base = `Processing ${job.processed_items} of ${job.total_items}`;
      return stage ? `${base} · ${stage}` : base;
    }
    return stage || (job.status === "queued" ? "Waiting in queue..." : "Working...");
  }

  if (job.status === "completed") {
    if (job.total_items === 0) return "Done";
    const base = `${job.successful_items} ${job.successful_items === 1 ? "item" : "items"} processed`;
    return job.skipped_items > 0 ? `${base} · ${job.skipped_items} skipped` : base;
  }

  if (job.total_items === 0) return jobStatusLabel(job.status);
  const parts: string[] = [];
  if (job.successful_items > 0) parts.push(`${job.successful_items} succeeded`);
  if (job.failed_items > 0) parts.push(`${job.failed_items} failed`);
  if (job.skipped_items > 0) parts.push(`${job.skipped_items} skipped`);
  return parts.length > 0 ? parts.join(" · ") : `${job.processed_items} of ${job.total_items} items`;
}

export default function ProcessingJobsPage() {
  const queryClient = useQueryClient();
  const [tab, setTab] = React.useState<JobTab>("all");
  const [nowMs, setNowMs] = React.useState(() => Date.now());

  const jobsQuery = useQuery({
    queryKey: ["jobs", "list"],
    queryFn: () => api.listJobs({ limit: 10, offset: 0 }),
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

  const allItems = React.useMemo(() => jobsQuery.data?.items ?? [], [jobsQuery.data]);
  const runningItems = React.useMemo(
    () => allItems.filter((j) => isJobActive(j.status)),
    [allItems],
  );
  const completedItems = React.useMemo(
    () => allItems.filter((j) => j.status === "completed"),
    [allItems],
  );
  const issueItems = React.useMemo(
    () => allItems.filter((j) => ISSUE_STATUSES.has(j.status)),
    [allItems],
  );

  const visibleItems =
    tab === "active"
      ? runningItems
      : tab === "completed"
        ? completedItems
        : tab === "issues"
          ? issueItems
          : allItems;

  return (
    <div className="mx-auto max-w-[1040px] space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
            Processing Jobs
          </h2>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Your 10 most recent tasks — live progress, completions, and retries.
          </p>
        </div>

        <Button
          size="sm"
          variant="secondary"
          onClick={() => jobsQuery.refetch()}
          className="rounded-xl bg-[var(--bg-surface)] shadow-2xs"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${jobsQuery.isFetching ? "animate-spin" : ""}`} />
          Refresh
        </Button>
      </div>

      {/* Summary Strip */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="flex items-center justify-between rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-[var(--shadow-panel)]">
          <div>
            <p className="text-[11px] font-medium text-[var(--text-muted)]">Running Now</p>
            <p className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[var(--text-primary)] tabular-nums">
              {runningItems.length}
            </p>
          </div>
          <span
            className={`flex h-10 w-10 items-center justify-center rounded-xl ${runningItems.length > 0
                ? "bg-[var(--accent-muted)] text-[var(--accent)]"
                : "bg-[var(--bg-elevated)] text-[var(--text-muted)]"
              }`}
          >
            {runningItems.length > 0 ? (
              <Loader2 className="h-5 w-5 animate-spin" />
            ) : (
              <Activity className="h-5 w-5" />
            )}
          </span>
        </div>

        <div className="flex items-center justify-between rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-[var(--shadow-panel)]">
          <div>
            <p className="text-[11px] font-medium text-[var(--text-muted)]">Completed (Last 10)</p>
            <p className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[var(--text-primary)] tabular-nums">
              {completedItems.length}
            </p>
          </div>
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-[var(--success-muted)] text-[var(--success)]">
            <CheckCircle2 className="h-5 w-5" />
          </span>
        </div>

        <div className="flex items-center justify-between rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-[var(--shadow-panel)]">
          <div>
            <p className="text-[11px] font-medium text-[var(--text-muted)]">Needs Attention</p>
            <p className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[var(--text-primary)] tabular-nums">
              {issueItems.length}
            </p>
          </div>
          <span
            className={`flex h-10 w-10 items-center justify-center rounded-xl ${issueItems.length > 0
                ? "bg-[var(--warning-muted)] text-[var(--warning)]"
                : "bg-[var(--bg-elevated)] text-[var(--text-muted)]"
              }`}
          >
            <AlertTriangle className="h-5 w-5" />
          </span>
        </div>
      </div>

      {/* Segmented Filter Tabs */}
      <div
        className="inline-flex flex-wrap items-center gap-1 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1.5 shadow-2xs"
        role="tablist"
        aria-label="Filter jobs"
      >
        {(
          [
            { id: "all", label: "All", count: allItems.length },
            { id: "active", label: "Running", count: runningItems.length },
            { id: "completed", label: "Completed", count: completedItems.length },
            { id: "issues", label: "Issues", count: issueItems.length },
          ] as const
        ).map((t) => {
          const selected = tab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={selected}
              onClick={() => setTab(t.id)}
              className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-1.5 text-xs font-medium transition-all duration-150 cursor-pointer ${selected
                  ? "bg-[var(--ink-pill)] text-[var(--ink-pill-fg)] shadow-xs"
                  : "text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
                }`}
            >
              <span>{t.label}</span>
              <span
                className={`rounded-full px-1.5 py-0.2 font-mono text-[10px] tabular-nums ${selected ? "bg-white/15" : "bg-[var(--bg-elevated)] text-[var(--text-muted)]"
                  }`}
              >
                {t.count}
              </span>
            </button>
          );
        })}
      </div>

      {jobsQuery.isError ? (
        <ErrorBanner error={jobsQuery.error} onRetry={() => jobsQuery.refetch()} />
      ) : null}
      {cancelMutation.isError ? <ErrorBanner error={cancelMutation.error} /> : null}
      {retryMutation.isError ? <ErrorBanner error={retryMutation.error} /> : null}

      {jobsQuery.isLoading ? (
        <div className="space-y-3">
          {Array.from({ length: 3 }).map((_, i) => (
            <SkeletonBlock key={i} className="h-28 rounded-2xl" />
          ))}
        </div>
      ) : visibleItems.length === 0 ? (
        <EmptyState
          icon={Activity}
          title={
            tab === "active"
              ? "Nothing is running right now"
              : tab === "issues"
                ? "No failed or cancelled jobs"
                : "No processing jobs yet"
          }
          description={
            tab === "active"
              ? "When you upload or process media or datasets, live progress appears here."
              : "Upload images or videos in Media Library or process a dataset to see tasks here."
          }
        />
      ) : (
        <div className="space-y-3">
          {visibleItems.map((job: ProcessingJobOut, idx: number) => {
            const active = isJobActive(job.status);
            const percent = computeProgressPercent(job);
            const elapsedMs =
              job.started_at && job.completed_at
                ? new Date(job.completed_at).getTime() - new Date(job.started_at).getTime()
                : job.started_at
                  ? nowMs - new Date(job.started_at).getTime()
                  : null;

            return (
              <motion.div
                key={job.id}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{
                  duration: 0.22,
                  delay: Math.min(idx * 0.03, 0.2),
                  ease: [0.22, 1, 0.36, 1],
                }}
                className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-[var(--shadow-panel)] transition-colors hover:border-[var(--border-strong)]"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex min-w-0 items-center gap-3">
                    <JobStatusBadgeIcon status={job.status} />
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-semibold text-[var(--text-primary)]">
                          {formatJobTitle(job.job_type)}
                        </span>
                        <StatusPill tone={jobTone(job.status)}>
                          {jobStatusLabel(job.status)}
                        </StatusPill>
                      </div>
                      <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
                        {formatProgressSummary(job)}
                      </p>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {job.media_asset_id ? (
                      <Link
                        href={`/library/${job.media_asset_id}`}
                        className="inline-flex items-center gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-app)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                      >
                        View Media
                        <ArrowUpRight className="h-3 w-3" />
                      </Link>
                    ) : null}
                    {job.dataset_id ? (
                      <Link
                        href={`/datasets/${job.dataset_id}`}
                        className="inline-flex items-center gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-app)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                      >
                        View Dataset
                        <ArrowUpRight className="h-3 w-3" />
                      </Link>
                    ) : null}
                    {active && job.status !== "cancel_requested" ? (
                      <Button
                        size="sm"
                        variant="danger"
                        disabled={cancelMutation.isPending}
                        onClick={() => cancelMutation.mutate(job.id)}
                        className="rounded-xl"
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
                        className="rounded-xl"
                      >
                        <RotateCw className="h-3 w-3" />
                        Retry
                      </Button>
                    ) : null}
                  </div>
                </div>

                {/* Progress Bar */}
                <div className="mt-3.5 space-y-1.5">
                  <div
                    role="progressbar"
                    aria-valuenow={percent}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]"
                  >
                    <motion.div
                      initial={false}
                      animate={{ width: `${percent}%` }}
                      transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
                      className={`h-full rounded-full ${job.status === "failed"
                          ? "bg-[var(--error)]"
                          : job.status === "completed"
                            ? "bg-[var(--success)]"
                            : "bg-[var(--accent)]"
                        }`}
                    />
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-muted)]">
                    <span>
                      Started {formatUtcDate(job.created_at)}
                      {job.completed_at ? ` · Finished ${formatUtcDate(job.completed_at)}` : ""}
                    </span>
                    <span className="font-mono font-medium text-[var(--text-secondary)] tabular-nums">
                      {percent}%
                      {elapsedMs != null && elapsedMs >= 0
                        ? ` · ${formatDurationMs(elapsedMs)}`
                        : ""}
                    </span>
                  </div>
                </div>

                {job.error_summary ? (
                  <pre className="mt-2.5 max-h-24 overflow-auto rounded-xl border border-[var(--error)]/30 bg-[var(--error-muted)] p-2.5 font-mono text-[11px] text-[var(--error)]">
                    {job.error_summary}
                  </pre>
                ) : null}
              </motion.div>
            );
          })}
        </div>
      )}
    </div>
  );
}
