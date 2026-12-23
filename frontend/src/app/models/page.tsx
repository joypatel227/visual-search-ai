"use client";

import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { Cpu } from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { formatBytes } from "@/lib/formatting/format";
import { Panel, StatusPill } from "@/components/ui/primitives";
import { EmptyState, ErrorBanner, SkeletonBlock } from "@/components/ui/states";
import type { DetectorSummaryOut, ModelSummaryOut } from "@/types/api";

export default function ModelsPage() {
  const modelsQuery = useQuery({
    queryKey: ["models", "list"],
    queryFn: api.listModels,
  });
  const detectorsQuery = useQuery({
    queryKey: ["detectors", "list"],
    queryFn: api.listDetectors,
  });
  const statusQuery = useQuery({
    queryKey: ["models", "status"],
    queryFn: api.getModelsStatus,
  });
  const defaultQuery = useQuery({
    queryKey: ["models", "default"],
    queryFn: api.getDefaultModel,
  });
  const adaptationsQuery = useQuery({
    queryKey: ["models", "adaptations"],
    queryFn: api.getModelAdaptations,
  });

  const models = modelsQuery.data?.items ?? [];
  const detectors = detectorsQuery.data?.items ?? [];
  const activeDefault = defaultQuery.data as Record<string, unknown> | undefined;
  const statusData = statusQuery.data as Record<string, unknown> | undefined;
  const adaptations = (adaptationsQuery.data?.adapted_versions as Array<Record<string, unknown>>) ?? [];

  const loadedEncoders =
    (statusData?.loaded_encoders as Array<Record<string, unknown>> | undefined) ?? [];
  const loadedDetectors =
    (statusData?.loaded_detectors as Array<Record<string, unknown>> | undefined) ?? [];

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <div>
        <h2 className="text-lg font-semibold text-[var(--text-primary)]">AI Models Workspace</h2>
        <p className="text-xs text-[var(--text-secondary)]">
          Inspect locally cached vision-language encoders, object detectors, runtime memory flags, and model lifecycle provenance. Models stay lazy until an inference request runs.
        </p>
      </div>

      {modelsQuery.isError ? (
        <ErrorBanner error={modelsQuery.error} onRetry={() => modelsQuery.refetch()} />
      ) : null}

      {/* Active Baseline Summary */}
      <div className="grid gap-4 md:grid-cols-3">
        <Panel className="p-4 space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium text-[var(--text-muted)] uppercase">
              Active Default Embedding Model
            </span>
            <StatusPill tone="success">
              {String(activeDefault?.source ?? "pretrained_baseline").replaceAll("_", " ")}
            </StatusPill>
          </div>
          <p className="font-mono text-sm font-semibold text-[var(--text-primary)]">
            {String(activeDefault?.model_identifier ?? "openai/clip-vit-base-patch32")}
          </p>
          <p className="font-mono text-[11px] text-[var(--text-muted)]">
            rev {String(activeDefault?.model_revision ?? "").slice(0, 12)}
          </p>
        </Panel>

        <Panel className="p-4 space-y-1.5">
          <span className="text-[11px] font-medium text-[var(--text-muted)] uppercase">
            Runtime &amp; Compute Device
          </span>
          <p className="font-mono text-sm font-semibold text-[var(--text-primary)]">
            Device: {String(statusData?.device_preference ?? "cpu")} · Precision:{" "}
            {String(statusData?.precision_preference ?? "auto")}
          </p>
          <p className="text-xs text-[var(--text-secondary)]">
            Offline mode: {String(statusData?.offline_mode ?? true)} · FAISS available:{" "}
            {String(statusData?.faiss_available ?? false)}
          </p>
        </Panel>

        <Panel className="p-4 space-y-1.5">
          <span className="text-[11px] font-medium text-[var(--text-muted)] uppercase">
            Memory Residency
          </span>
          <div className="flex flex-wrap gap-2 pt-1">
            <StatusPill
              tone={loadedEncoders.some((e) => Boolean(e.loaded)) ? "accent" : "neutral"}
            >
              CLIP:{" "}
              {loadedEncoders.some((e) => Boolean(e.loaded)) ? "Loaded in RAM" : "Lazy / Unloaded"}
            </StatusPill>
            <StatusPill
              tone={loadedDetectors.some((d) => Boolean(d.loaded)) ? "accent" : "neutral"}
            >
              RT-DETR:{" "}
              {loadedDetectors.some((d) => Boolean(d.loaded)) ? "Loaded in RAM" : "Lazy / Unloaded"}
            </StatusPill>
          </div>
          <p className="text-[11px] text-[var(--text-muted)]">
            Promotions &amp; weight loading are strictly governed via backend &amp; CLI safety gates.
          </p>
        </Panel>
      </div>

      {/* Embedding Encoders Registry */}
      <Panel className="p-4 space-y-3">
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">
          Multimodal Encoders ({models.length})
        </h3>
        {modelsQuery.isLoading ? (
          <SkeletonBlock className="h-32" />
        ) : models.length === 0 ? (
          <EmptyState
            icon={Cpu}
            title="No multimodal encoders found"
            description="Check storage/models/ or run model verification."
          />
        ) : (
          <div className="grid gap-3 md:grid-cols-2">
            {models.map((m: ModelSummaryOut) => {
              const isDefault =
                m.model_identifier === String(activeDefault?.model_identifier ?? "");
              return (
                <div
                  key={`${m.model_identifier}-${m.model_revision}`}
                  className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-app)] p-3.5 space-y-2"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <p className="font-mono text-xs font-semibold text-[var(--text-primary)]">
                        {m.model_identifier}
                      </p>
                      <p className="font-mono text-[10px] text-[var(--text-muted)]">
                        {m.architecture} · {m.embedding_dimension}d · rev {m.model_revision.slice(0, 12)}
                      </p>
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {isDefault ? <StatusPill tone="accent">Default</StatusPill> : null}
                      <StatusPill tone={m.artifacts_available ? "success" : "warning"}>
                        {m.artifacts_available ? "Offline Ready" : "Unavailable offline"}
                      </StatusPill>
                    </div>
                  </div>
                  <p className="text-xs text-[var(--text-secondary)]">
                    Size: <span className="font-mono">{formatBytes(m.artifact_bytes)}</span> ·
                    License: {m.license ?? "See model card"}
                  </p>
                  {m.limitations ? (
                    <p className="text-[11px] text-[var(--text-muted)]">{m.limitations}</p>
                  ) : null}
                </div>
              );
            })}
          </div>
        )}
      </Panel>

      {/* Object Detectors */}
      <Panel className="p-4 space-y-3">
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">
          Object Detectors ({detectors.length})
        </h3>
        {detectorsQuery.isLoading ? (
          <SkeletonBlock className="h-24" />
        ) : (
          <div className="grid gap-3 md:grid-cols-2">
            {detectors.map((d: DetectorSummaryOut) => (
              <div
                key={`${d.model_identifier}-${d.model_revision}`}
                className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-app)] p-3.5 space-y-1.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="font-mono text-xs font-semibold text-[var(--text-primary)]">
                    {d.model_identifier}
                  </p>
                  <div className="flex gap-1">
                    <StatusPill tone={d.closed_vocabulary ? "warning" : "neutral"}>
                      {d.closed_vocabulary ? `${d.num_classes}-class Closed Vocab` : "Open Vocab"}
                    </StatusPill>
                    <StatusPill tone={d.artifacts_available ? "success" : "warning"}>
                      {d.artifacts_available ? "Offline Ready" : "Unavailable offline"}
                    </StatusPill>
                  </div>
                </div>
                <p className="text-xs text-[var(--text-secondary)]">
                  Architecture: <span className="font-mono">{d.architecture}</span> ·{" "}
                  {formatBytes(d.artifact_bytes)} · License: {d.license ?? "Apache-2.0"}
                </p>
                {d.limitations ? (
                  <p className="text-[11px] text-[var(--text-muted)]">{d.limitations}</p>
                ) : null}
              </div>
            ))}
          </div>
        )}
      </Panel>

      {/* Phase 10 Adapted Versions */}
      <Panel className="p-4 space-y-3">
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">
          Adapted Model Versions &amp; Promotion Status
        </h3>
        {adaptations.length === 0 ? (
          <p className="text-xs text-[var(--text-secondary)]">
            No adapted model checkpoints are registered in SQLite (<code className="font-mono">adapted_model_versions</code>). Pretrained CLIP ViT-B/32 remains active. Inspect the{" "}
            <a href="/training" className="text-[var(--accent)] hover:underline">
              Training Workspace
            </a>{" "}
            for synthetic smoke-test rejection provenance.
          </p>
        ) : (
          <div className="space-y-2 text-xs">
            {adaptations.map((av, idx) => (
              <div
                key={String(av.id ?? idx)}
                className="flex flex-wrap items-center justify-between gap-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-3"
              >
                <div>
                  <p className="font-mono font-medium text-[var(--text-primary)]">
                    {String(av.model_identifier)} ({String(av.model_revision)})
                  </p>
                  <p className="text-[11px] text-[var(--text-secondary)]">
                    {String(av.promotion_reason ?? av.adaptation_level ?? "")}
                  </p>
                </div>
                <StatusPill
                  tone={
                    av.status === "promoted"
                      ? "success"
                      : av.status === "rejected"
                        ? "error"
                        : "warning"
                  }
                >
                  {String(av.status)}
                </StatusPill>
              </div>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}

