import type { JobStatusType } from "@/types/api";

export const TERMINAL_JOB_STATUSES: ReadonlySet<JobStatusType> = new Set([
  "completed",
  "completed_with_errors",
  "failed",
  "cancelled",
  "interrupted",
]);

export function isJobActive(status: JobStatusType): boolean {
  return status === "queued" || status === "running" || status === "cancel_requested" || status === "pending";
}

export function getJobPollIntervalMs(hasActiveJobs: boolean): number | false {
  return hasActiveJobs ? 1200 : false;
}

