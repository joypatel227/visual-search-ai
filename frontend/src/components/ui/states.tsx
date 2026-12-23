"use client";

import * as React from "react";
import { AlertTriangle, RefreshCw, ServerOff } from "lucide-react";
import { formatApiErrorMessage } from "@/lib/errors/apiError";
import { Button, Panel } from "@/components/ui/primitives";

export function SkeletonBlock({ className = "h-24 w-full" }: { className?: string }) {
  return (
    <div
      aria-hidden="true"
      className={`animate-pulse rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 ${className}`}
    />
  );
}

export function EmptyState({
  icon: Icon,
  title,
  description,
  actionLabel,
  onAction,
  secondaryNote,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
  secondaryNote?: string;
}) {
  return (
    <Panel className="flex flex-col items-center justify-center px-6 py-12 text-center">
      <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]">
        <Icon className="h-5 w-5" />
      </div>
      <h3 className="text-sm font-semibold text-[var(--text-primary)]">{title}</h3>
      <p className="mt-1.5 max-w-md text-xs leading-5 text-[var(--text-secondary)]">
        {description}
      </p>
      {secondaryNote ? (
        <p className="mt-2 font-mono text-[11px] text-[var(--text-muted)]">{secondaryNote}</p>
      ) : null}
      {actionLabel && onAction ? (
        <Button onClick={onAction} size="sm" variant="secondary" className="mt-4">
          {actionLabel}
        </Button>
      ) : null}
    </Panel>
  );
}

export function ErrorBanner({
  error,
  onRetry,
  className = "",
}: {
  error: unknown;
  onRetry?: () => void;
  className?: string;
}) {
  if (!error) return null;
  const formatted = formatApiErrorMessage(error);
  const isOffline = formatted.code === "network_offline";
  const Icon = isOffline ? ServerOff : AlertTriangle;

  return (
    <div
      role="alert"
      className={`rounded-lg border border-[var(--error)]/40 bg-[var(--error-muted)] p-3.5 text-sm ${className}`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <Icon className="mt-0.5 h-4 w-4 shrink-0 text-[var(--error)]" />
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold capitalize text-[var(--text-primary)]">
                {formatted.title}
              </span>
              <span className="rounded bg-[var(--bg-app)]/70 px-1.5 py-0.5 font-mono text-[11px] text-[var(--error)]">
                {formatted.code}
              </span>
            </div>
            <p className="text-xs leading-5 text-[var(--text-primary)]">
              {formatted.description}
            </p>
            {formatted.recoveryHint ? (
              <p className="text-xs text-[var(--text-secondary)]">
                Next step: {formatted.recoveryHint}
              </p>
            ) : null}
            {formatted.requestId ? (
              <p className="font-mono text-[11px] text-[var(--text-muted)]">
                request_id: {formatted.requestId}
              </p>
            ) : null}
          </div>
        </div>
        {onRetry ? (
          <Button variant="secondary" size="sm" onClick={onRetry}>
            <RefreshCw className="h-3.5 w-3.5" />
            Retry
          </Button>
        ) : null}
      </div>
    </div>
  );
}

