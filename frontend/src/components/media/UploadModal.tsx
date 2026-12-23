"use client";

import * as React from "react";
import { CheckCircle2, FileWarning, Trash2, UploadCloud } from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { formatBytes } from "@/lib/formatting/format";
import {
  MAX_BATCH_FILES,
  validateLocalMediaFile,
} from "@/lib/validation/schemas";
import {
  Button,
  Dialog,
  DialogContent,
  DialogTrigger,
  Input,
  Select,
  StatusPill,
} from "@/components/ui/primitives";
import { ErrorBanner } from "@/components/ui/states";
import type {
  BatchMediaUploadData,
  DatasetOut,
  DatasetSplitType,
  MediaUploadData,
} from "@/types/api";

interface StagedFileItem {
  file: File;
  kind: "image" | "video" | null;
  error: string | null;
}

export function UploadModal({
  datasets,
  defaultDatasetId = "",
  onUploaded,
}: {
  datasets: DatasetOut[];
  defaultDatasetId?: string;
  onUploaded: () => void;
}) {
  const [open, setOpen] = React.useState(false);
  const [staged, setStaged] = React.useState<StagedFileItem[]>([]);
  const [datasetId, setDatasetId] = React.useState(defaultDatasetId);
  const [split, setSplit] = React.useState<DatasetSplitType>("unspecified");
  const [caption, setCaption] = React.useState("");
  const [progress, setProgress] = React.useState<number>(0);
  const [uploading, setUploading] = React.useState(false);
  const [singleOutcome, setSingleOutcome] = React.useState<MediaUploadData | null>(null);
  const [batchOutcome, setBatchOutcome] = React.useState<BatchMediaUploadData | null>(null);
  const [submitError, setSubmitError] = React.useState<unknown>(null);
  const abortRef = React.useRef<AbortController | null>(null);
  const inputRef = React.useRef<HTMLInputElement | null>(null);

  const addFiles = (files: FileList | File[]) => {
    const incoming = Array.from(files).map((file) => ({
      file,
      ...validateLocalMediaFile(file),
    }));
    setSingleOutcome(null);
    setBatchOutcome(null);
    setSubmitError(null);
    setStaged((prev) => [...prev, ...incoming].slice(0, MAX_BATCH_FILES));
  };

  const validFiles = staged.filter((x) => x.error === null);
  const singleMode = validFiles.length === 1;

  const handleUpload = async () => {
    if (validFiles.length === 0) return;
    setUploading(true);
    setProgress(0);
    setSubmitError(null);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      if (singleMode) {
        const item = validFiles[0]!;
        const data =
          item.kind === "video"
            ? await api.uploadVideo(item.file, {
                dataset_id: datasetId || undefined,
                split,
                caption: caption.trim() || undefined,
                onProgress: setProgress,
                signal: ctrl.signal,
              })
            : await api.uploadImage(item.file, {
                dataset_id: datasetId || undefined,
                split,
                caption: caption.trim() || undefined,
                onProgress: setProgress,
                signal: ctrl.signal,
              });
        setSingleOutcome(data);
      } else {
        const data = await api.uploadBatch(
          validFiles.map((x) => x.file),
          {
            dataset_id: datasetId || undefined,
            split,
            onProgress: setProgress,
            signal: ctrl.signal,
          },
        );
        setBatchOutcome(data);
      }
      onUploaded();
    } catch (err) {
      setSubmitError(err);
    } finally {
      setUploading(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button size="md" variant="primary">
          <UploadCloud className="h-4 w-4" />
          Upload Media
        </Button>
      </DialogTrigger>
      <DialogContent
        title="Upload Local Images or Videos"
        description={`Supports JPEG, PNG, WebP (<=25 MiB) and MP4, MOV, WebM, MKV (<=100 MiB). Up to ${MAX_BATCH_FILES} files per batch; SHA-256 deduplicates identical files automatically.`}
      >
        <div className="space-y-4">
          <div
            onDragOver={(ev) => ev.preventDefault()}
            onDrop={(ev) => {
              ev.preventDefault();
              if (ev.dataTransfer.files?.length) addFiles(ev.dataTransfer.files);
            }}
            className="flex flex-col items-center justify-center rounded-lg border border-dashed border-[var(--border-strong)] bg-[var(--bg-app)] p-6 text-center"
          >
            <UploadCloud className="mb-2 h-6 w-6 text-[var(--accent)]" />
            <p className="text-xs font-medium text-[var(--text-primary)]">
              Drag and drop image or video files here
            </p>
            <p className="mt-1 text-[11px] text-[var(--text-muted)]">
              Files are validated by decoded bitstream on the local backend.
            </p>
            <input
              ref={inputRef}
              type="file"
              multiple
              accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/webm,video/x-matroska"
              className="hidden"
              onChange={(ev) => {
                if (ev.target.files?.length) addFiles(ev.target.files);
                ev.currentTarget.value = "";
              }}
            />
            <Button
              size="sm"
              variant="secondary"
              className="mt-3"
              onClick={() => inputRef.current?.click()}
            >
              Choose files
            </Button>
          </div>

          {staged.length > 0 ? (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
                <span>
                  Staged files ({staged.length}/{MAX_BATCH_FILES})
                </span>
                <button
                  type="button"
                  onClick={() => setStaged([])}
                  className="text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  Clear all
                </button>
              </div>
              <ul className="max-h-40 space-y-1.5 overflow-y-auto">
                {staged.map((item, idx) => (
                  <li
                    key={`${item.file.name}-${idx}`}
                    className="flex items-center justify-between gap-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] px-2.5 py-1.5 text-xs"
                  >
                    <div className="min-w-0">
                      <p className="truncate font-medium text-[var(--text-primary)]">
                        {item.file.name}
                      </p>
                      <p className="text-[11px] text-[var(--text-muted)]">
                        {formatBytes(item.file.size)}
                        {item.error ? ` — ${item.error}` : ` · ${item.kind}`}
                      </p>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      {item.error ? (
                        <StatusPill tone="error">
                          <FileWarning className="h-3 w-3" /> invalid
                        </StatusPill>
                      ) : (
                        <StatusPill tone="success">ready</StatusPill>
                      )}
                      <button
                        type="button"
                        aria-label={`Remove ${item.file.name}`}
                        onClick={() => setStaged((s) => s.filter((_, i) => i !== idx))}
                        className="p-1 text-[var(--text-muted)] hover:text-[var(--error)] cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs text-[var(--text-secondary)]">
                Attach to Dataset (optional)
              </label>
              <Select
                value={datasetId}
                onChange={(e) => setDatasetId(e.target.value)}
                className="w-full text-xs"
              >
                <option value="">None (Global library only)</option>
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.name}
                  </option>
                ))}
              </Select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[var(--text-secondary)]">Split</label>
              <Select
                value={split}
                onChange={(e) => setSplit(e.target.value as DatasetSplitType)}
                className="w-full text-xs"
              >
                <option value="unspecified">Unspecified</option>
                <option value="train">Train</option>
                <option value="validation">Validation</option>
                <option value="test">Test</option>
              </Select>
            </div>
          </div>

          {singleMode ? (
            <div>
              <label className="mb-1 block text-xs text-[var(--text-secondary)]">
                Optional Initial Caption
              </label>
              <Input
                value={caption}
                onChange={(e) => setCaption(e.target.value)}
                placeholder="Describe this asset for lexical and dataset search..."
                className="text-xs"
              />
            </div>
          ) : null}

          {uploading ? (
            <div className="space-y-1">
              <div className="flex justify-between text-xs text-[var(--text-secondary)]">
                <span>Uploading to local storage...</span>
                <span className="font-mono tabular-nums">{progress}%</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded bg-[var(--bg-app)]">
                <div
                  className="h-full bg-[var(--accent)] transition-[width] duration-150"
                  style={{ width: `${progress}%` }}
                />
              </div>
            </div>
          ) : null}

          {submitError ? <ErrorBanner error={submitError} /> : null}

          {singleOutcome ? (
            <div className="flex items-start gap-2 rounded-md border border-[var(--success)]/35 bg-[var(--success-muted)] p-3 text-xs">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[var(--success)]" />
              <div>
                <p className="font-medium text-[var(--text-primary)]">
                  {singleOutcome.is_duplicate
                    ? "Exact SHA-256 duplicate detected — reused existing local asset cleanly."
                    : "Media uploaded and validated."}
                </p>
                <p className="mt-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
                  {singleOutcome.asset.original_filename} ({singleOutcome.asset.id.slice(0, 8)}) — Not yet searchable until processed & indexed.
                </p>
              </div>
            </div>
          ) : null}

          {batchOutcome ? (
            <div className="space-y-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-app)] p-3 text-xs">
              <p className="font-medium text-[var(--text-primary)]">
                Batch result: {batchOutcome.created_count} created ·{" "}
                {batchOutcome.duplicate_count} deduplicated · {batchOutcome.failed_count} failed
              </p>
              <ul className="space-y-1 pt-1 text-[11px]">
                {batchOutcome.items.map((it, i) => (
                  <li key={`${it.filename}-${i}`} className="flex justify-between gap-2">
                    <span className="truncate">{it.filename}</span>
                    <span
                      className={
                        it.status === "failed"
                          ? "text-[var(--error)]"
                          : "text-[var(--success)]"
                      }
                    >
                      {it.error ? `${it.status}: ${it.error}` : it.status}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}

          <div className="flex justify-end gap-2 pt-1">
            {uploading ? (
              <Button variant="danger" size="sm" onClick={() => abortRef.current?.abort()}>
                Cancel upload
              </Button>
            ) : null}
            <Button
              size="md"
              disabled={uploading || validFiles.length === 0}
              onClick={handleUpload}
            >
              {uploading
                ? "Uploading..."
                : validFiles.length > 1
                  ? `Upload ${validFiles.length} files`
                  : "Upload file"}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}

