"use client";

import * as React from "react";
import Link from "next/link";
import { Cpu } from "lucide-react";
import { api } from "@/lib/api/endpoints";
import {
  Button,
  Dialog,
  DialogContent,
  DialogTrigger,
  StatusPill,
  Switch,
} from "@/components/ui/primitives";
import { ErrorBanner } from "@/components/ui/states";
import type { MediaProcessResponseData, MediaType } from "@/types/api";

export function ProcessMediaDialog({
  mediaId,
  mediaType,
  filename,
  onStarted,
}: {
  mediaId: string;
  mediaType: MediaType;
  filename: string;
  onStarted: (res: MediaProcessResponseData) => void;
}) {
  const [open, setOpen] = React.useState(false);
  const [generateEmbedding, setGenerateEmbedding] = React.useState(true);
  const [detectObjects, setDetectObjects] = React.useState(false);
  const [generateRegionEmbeddings, setGenerateRegionEmbeddings] = React.useState(false);
  const [sampleVideoFrames, setSampleVideoFrames] = React.useState(true);
  const [generateVideoEmbeddings, setGenerateVideoEmbeddings] = React.useState(true);
  const [syncIndexes, setSyncIndexes] = React.useState(true);
  const [createMissingIndexes, setCreateMissingIndexes] = React.useState(true);
  const [force, setForce] = React.useState(false);
  const [submitting, setSubmitting] = React.useState(false);
  const [jobResult, setJobResult] = React.useState<MediaProcessResponseData | null>(null);
  const [error, setError] = React.useState<unknown>(null);

  const handleSubmit = async () => {
    setSubmitting(true);
    setError(null);
    try {
      const res = await api.processMedia(mediaId, {
        generate_embedding: mediaType === "image" ? generateEmbedding : false,
        detect_objects: mediaType === "image" ? detectObjects : false,
        generate_region_embeddings: mediaType === "image" ? generateRegionEmbeddings : false,
        sample_video_frames: mediaType === "video" ? sampleVideoFrames : false,
        generate_video_embeddings: mediaType === "video" ? generateVideoEmbeddings : false,
        sync_indexes: syncIndexes,
        create_missing_indexes: createMissingIndexes,
        force,
        run_in_background: true,
      });
      setJobResult(res);
      onStarted(res);
    } catch (err) {
      setError(err);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button size="sm" variant="primary">
          <Cpu className="h-3.5 w-3.5" />
          Process Asset
        </Button>
      </DialogTrigger>
      <DialogContent
        title={`Configure Processing: ${filename}`}
        description="Heavy stages run explicitly via SQLite background worker jobs under shared ML inference locking."
      >
        <div className="space-y-4">
          {mediaType === "image" ? (
            <div className="space-y-2.5 text-xs">
              <div className="flex items-center justify-between">
                <div>
                  <p className="font-medium text-[var(--text-primary)]">Global CLIP ViT-B/32 Embedding</p>
                  <p className="text-[var(--text-muted)]">Required for image semantic & hybrid search (~97ms warm CPU).</p>
                </div>
                <Switch checked={generateEmbedding} onCheckedChange={setGenerateEmbedding} />
              </div>

              <div className="flex items-center justify-between">
                <div>
                  <p className="font-medium text-[var(--text-primary)]">RT-DETR R18 Object Detection</p>
                  <p className="text-[var(--text-muted)]">Extracts COCO bounding boxes (~360ms/image CPU).</p>
                </div>
                <Switch
                  checked={detectObjects}
                  onCheckedChange={(v) => {
                    setDetectObjects(v);
                    if (!v) setGenerateRegionEmbeddings(false);
                  }}
                />
              </div>

              <div className="flex items-center justify-between">
                <div>
                  <p className="font-medium text-[var(--text-primary)]">Object Region CLIP Embeddings</p>
                  <p className="text-[var(--text-muted)]">Enables region & 2D spatial search over detected crops.</p>
                </div>
                <Switch
                  checked={generateRegionEmbeddings}
                  disabled={!detectObjects}
                  onCheckedChange={setGenerateRegionEmbeddings}
                />
              </div>
            </div>
          ) : (
            <div className="space-y-2.5 text-xs">
              <div className="flex items-center justify-between">
                <div>
                  <p className="font-medium text-[var(--text-primary)]">FFmpeg Keyframe Sampling</p>
                  <p className="text-[var(--text-muted)]">Uniform orientation-aware frame & segment extraction.</p>
                </div>
                <Switch checked={sampleVideoFrames} onCheckedChange={setSampleVideoFrames} />
              </div>
              <div className="flex items-center justify-between">
                <div>
                  <p className="font-medium text-[var(--text-primary)]">Frame & Segment CLIP Embeddings</p>
                  <p className="text-[var(--text-muted)]">Generates static frame and mean-pooled segment vectors.</p>
                </div>
                <Switch checked={generateVideoEmbeddings} onCheckedChange={setGenerateVideoEmbeddings} />
              </div>
            </div>
          )}

          <div className="space-y-2.5 border-t border-[var(--border-subtle)] pt-3 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-primary)]">Synchronize Vector & Lexical Indexes</span>
              <Switch checked={syncIndexes} onCheckedChange={setSyncIndexes} />
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-primary)]">Create Missing Global Index Automatically</span>
              <Switch
                checked={createMissingIndexes}
                disabled={!syncIndexes}
                onCheckedChange={setCreateMissingIndexes}
              />
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-secondary)]">Force recompute existing artifacts</span>
              <Switch checked={force} onCheckedChange={setForce} />
            </div>
          </div>

          {error ? <ErrorBanner error={error} /> : null}

          {jobResult ? (
            <div className="rounded-md border border-[var(--success)]/35 bg-[var(--success-muted)] p-3 text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-[var(--text-primary)]">
                  Job queued in SQLite worker
                </span>
                <StatusPill tone="accent">{jobResult.status}</StatusPill>
              </div>
              <div className="mt-2 flex items-center justify-between">
                <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                  job_id: {jobResult.job_id}
                </span>
                <Link
                  href="/processing"
                  className="font-medium text-[var(--accent)] hover:underline"
                >
                  Monitor in Processing Jobs →
                </Link>
              </div>
            </div>
          ) : null}

          <div className="flex justify-end gap-2">
            <Button variant="secondary" size="md" onClick={() => setOpen(false)}>
              Close
            </Button>
            <Button size="md" disabled={submitting} onClick={handleSubmit}>
              {submitting ? "Queueing..." : "Queue Processing Job"}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}

