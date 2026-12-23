"use client";

import * as React from "react";
import { AlertCircle, ExternalLink, Play } from "lucide-react";
import { formatDurationMs } from "@/lib/formatting/format";
import { Button } from "@/components/ui/primitives";

export function VideoTimestampPlayer({
  src,
  posterUrl,
  targetSeekMs,
  activeStartMs,
  activeEndMs,
  onClearSeek,
  title = "Video player",
}: {
  src: string;
  posterUrl?: string | null;
  targetSeekMs?: number | null;
  activeStartMs?: number | null;
  activeEndMs?: number | null;
  onClearSeek?: () => void;
  title?: string;
}) {
  const videoRef = React.useRef<HTMLVideoElement | null>(null);
  const [readySrc, setReadySrc] = React.useState<string | null>(null);
  const [currentMs, setCurrentMs] = React.useState(0);
  const [durationMs, setDurationMs] = React.useState(0);
  const [errorState, setErrorState] = React.useState<{ src: string; msg: string } | null>(null);

  const metadataReady = readySrc === src;
  const codecError = errorState?.src === src ? errorState.msg : null;

  const performSeek = React.useCallback(
    (ms: number) => {
      const el = videoRef.current;
      if (!el || !Number.isFinite(ms)) return;
      const clampedSec = Math.max(0, ms / 1000);
      if (el.readyState >= 1) {
        el.currentTime = clampedSec;
        setCurrentMs(Math.round(clampedSec * 1000));
      }
    },
    [],
  );

  React.useEffect(() => {
    if (metadataReady && targetSeekMs != null && targetSeekMs >= 0) {
      performSeek(targetSeekMs);
    }
  }, [metadataReady, targetSeekMs, performSeek]);

  return (
    <div className="space-y-2.5">
      <div className="overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-black">
        {codecError ? (
          <div className="flex flex-col items-center justify-center gap-2 p-6 text-center text-xs text-[var(--text-secondary)]">
            <AlertCircle className="h-5 w-5 text-[var(--warning)]" />
            <p className="max-w-md text-[var(--text-primary)]">{codecError}</p>
            <a
              href={src}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-2.5 py-1 text-xs text-[var(--accent)] hover:underline"
            >
              Open raw video stream
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        ) : (
          <video
            ref={videoRef}
            src={src}
            poster={posterUrl ?? undefined}
            controls
            preload="metadata"
            aria-label={title}
            className="max-h-[380px] w-full bg-black object-contain"
            onLoadedMetadata={(ev) => {
              const el = ev.currentTarget;
              setReadySrc(src);
              if (Number.isFinite(el.duration)) {
                setDurationMs(Math.round(el.duration * 1000));
              }
              if (targetSeekMs != null && targetSeekMs >= 0) {
                el.currentTime = Math.max(0, targetSeekMs / 1000);
              }
            }}
            onTimeUpdate={(ev) => {
              setCurrentMs(Math.round(ev.currentTarget.currentTime * 1000));
            }}
            onError={() => {
              setErrorState({
                src,
                msg: "Browser could not decode this local video stream directly (codec may be unsupported in this browser).",
              });
            }}
          />
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-secondary)]">
        <div className="flex items-center gap-3 font-mono tabular-nums">
          <span>Position: {formatDurationMs(currentMs)}</span>
          {durationMs > 0 ? <span>/ {formatDurationMs(durationMs)}</span> : null}
        </div>
        <div className="flex items-center gap-2">
          {activeStartMs != null ? (
            <Button
              size="sm"
              variant="secondary"
              disabled={!metadataReady}
              onClick={() => {
                performSeek(activeStartMs);
                void videoRef.current?.play().catch(() => {});
              }}
            >
              <Play className="h-3 w-3" />
              Seek to segment ({formatDurationMs(activeStartMs)}
              {activeEndMs != null && activeEndMs > activeStartMs
                ? ` – ${formatDurationMs(activeEndMs)}`
                : ""}
              )
            </Button>
          ) : null}
          {targetSeekMs != null && onClearSeek ? (
            <Button size="sm" variant="ghost" onClick={onClearSeek}>
              Reset marker
            </Button>
          ) : null}
        </div>
      </div>

      {durationMs > 0 && activeStartMs != null ? (
        <div
          aria-label="Matched temporal segment highlight"
          className="relative h-2 w-full overflow-hidden rounded bg-[var(--bg-elevated)]"
        >
          <div
            className="absolute top-0 bottom-0 rounded bg-[var(--accent)]/75"
            style={{
              left: `${Math.max(0, Math.min(100, (activeStartMs / durationMs) * 100))}%`,
              width: `${Math.max(
                2,
                Math.min(
                  100,
                  (((activeEndMs ?? activeStartMs + 500) - activeStartMs) / durationMs) * 100,
                ),
              )}%`,
            }}
          />
        </div>
      ) : null}
    </div>
  );
}

