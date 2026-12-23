"use client";

import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, GraduationCap, ShieldAlert, XCircle } from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { formatScore, provenanceLabel } from "@/lib/formatting/format";
import {
  TrainingLossChart,
  type TrainingEpochDatum,
} from "@/components/visualization/MetricsCharts";
import { Panel, Select, StatusPill } from "@/components/ui/primitives";
import { EmptyState, ErrorBanner, SkeletonBlock } from "@/components/ui/states";

export default function TrainingPage() {
  const [adaptationLevel, setAdaptationLevel] = React.useState("projection");

  const readinessQuery = useQuery({
    queryKey: ["training", "readiness", adaptationLevel],
    queryFn: () => api.getTrainingReadiness(adaptationLevel),
  });

  const experimentsQuery = useQuery({
    queryKey: ["training", "experiments"],
    queryFn: api.listTrainingExperiments,
  });

  const experiments = experimentsQuery.data?.items ?? [];
  const primaryExpId = String(experiments[0]?.experiment_id ?? "");

  const expDetailQuery = useQuery({
    queryKey: ["training", "experiments", primaryExpId],
    queryFn: () => api.getTrainingExperiment(primaryExpId),
    enabled: Boolean(primaryExpId),
  });

  const readiness = readinessQuery.data as Record<string, unknown> | undefined;
  const datasetSummary = (readiness?.dataset_summary as Record<string, unknown> | undefined) ?? {};
  const checks =
    (readiness?.checks as Record<string, Record<string, unknown>> | undefined) ?? {};
  const blockingReasons = (readiness?.blocking_reasons as string[] | undefined) ?? [];

  const expDetail = expDetailQuery.data as Record<string, unknown> | undefined;
  const expMetrics = (expDetail?.metrics as Record<string, unknown> | undefined) ?? {};
  const promotion =
    (expMetrics.promotion_decision as Record<string, unknown> | undefined) ?? {};
  const loraProbe = (expMetrics.lora_probe as Record<string, unknown> | undefined) ?? {};
  const rawHistory =
    (expDetail?.history as Array<Record<string, unknown>> | undefined) ?? [];

  const chartData: TrainingEpochDatum[] = rawHistory.map((h) => ({
    epoch: Number(h.epoch ?? 0),
    train_eval_loss: Number(h.train_eval_loss ?? h.train_batch_loss ?? 0),
    val_loss: Number(h.val_loss ?? 0),
    val_mrr: Number(h["val_mrr@5"] ?? 0),
  }));

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-[var(--text-primary)]">
            Training Readiness &amp; Adaptation Experiments
          </h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Inspect Phase 10 domain fine-tuning gates, verified dataset requirements, synthetic smoke verification curves, and why pretrained CLIP remains the default model.
          </p>
        </div>

        <Select
          aria-label="Inspect readiness for adaptation level"
          value={adaptationLevel}
          onChange={(e) => setAdaptationLevel(e.target.value)}
          className="text-xs"
        >
          <option value="projection">Projection Head</option>
          <option value="lora">LoRA Adapter</option>
          <option value="partial_finetune">Partial Fine-tune</option>
          <option value="full_finetune">Full Fine-tune</option>
        </Select>
      </div>

      {readinessQuery.isError ? (
        <ErrorBanner error={readinessQuery.error} onRetry={() => readinessQuery.refetch()} />
      ) : null}

      {/* Domain Training Blocked Notice (Honest Gate State) */}
      {readinessQuery.isLoading ? (
        <SkeletonBlock className="h-36" />
      ) : readiness ? (
        <Panel className="border-[var(--error)]/40 bg-[var(--error-muted)]/30 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-[var(--error)]" />
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                Domain Fine-Tuning Status:{" "}
                <span className="font-mono text-[var(--error)]">{String(readiness.status)}</span>
              </h3>
            </div>
            <div className="flex flex-wrap gap-1.5">
              <StatusPill tone={readiness.real_training_eligible ? "success" : "error"}>
                Real Training: {readiness.real_training_eligible ? "Eligible" : "Blocked"}
              </StatusPill>
              <StatusPill tone={readiness.smoke_test_eligible ? "accent" : "warning"}>
                Smoke Tests: {readiness.smoke_test_eligible ? "Eligible (CLI)" : "Blocked"}
              </StatusPill>
            </div>
          </div>

          <p className="text-xs text-[var(--text-secondary)]">
            Authorized dataset images:{" "}
            <strong className="font-mono text-[var(--text-primary)]">
              {String(datasetSummary.unique_images ?? 0)}
            </strong>{" "}
            (minimum pilot target 100) · Human-verified captions:{" "}
            <strong className="font-mono text-[var(--text-primary)]">
              {String(datasetSummary.human_verified_samples ?? 0)}
            </strong>{" "}
            (minimum 100). Execution stays strictly inside CLI{" "}
            <code className="font-mono">vsa-train</code> once data &amp; runtime gates pass.
          </p>

          {blockingReasons.length > 0 ? (
            <ul className="space-y-1 rounded border border-[var(--error)]/30 bg-[var(--bg-surface)] p-3 text-xs text-[var(--text-primary)]">
              {blockingReasons.map((reason, idx) => (
                <li key={idx} className="flex items-start gap-2">
                  <XCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--error)]" />
                  <span>{reason}</span>
                </li>
              ))}
            </ul>
          ) : null}

          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {Object.entries(checks).map(([k, val]) => {
              const passed = Boolean(val.passed);
              return (
                <div
                  key={k}
                  className="flex items-center justify-between gap-2 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs"
                >
                  <span className="truncate text-[var(--text-secondary)]">
                    {k.replaceAll("_", " ")}
                  </span>
                  {passed ? (
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--success)]" />
                  ) : (
                    <XCircle className="h-3.5 w-3.5 shrink-0 text-[var(--error)]" />
                  )}
                </div>
              );
            })}
          </div>
        </Panel>
      ) : null}

      {/* Executed Smoke-Test Experiment & Rejection Verdict */}
      {experiments.length === 0 ? (
        <EmptyState
          icon={GraduationCap}
          title="No training or smoke experiments saved yet"
          description="Run bounded projection/LoRA smoke tests via `vsa-train` CLI to verify gradients cleanly under storage/experiments/."
        />
      ) : expDetail ? (
        <div className="space-y-4">
          <Panel className="p-4 space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                    Smoke-Test Verification:{" "}
                    {String((expDetail.metadata as Record<string, unknown> | undefined)?.experiment_name ?? primaryExpId)}
                  </h3>
                  <StatusPill tone="warning">
                    {provenanceLabel(String(expDetail.provenance_classification ?? ""))}
                  </StatusPill>
                  <StatusPill tone={promotion.eligible ? "success" : "error"}>
                    Promotion: {String(promotion.status ?? "rejected")}
                  </StatusPill>
                </div>
                <p className="mt-1 text-xs text-[var(--text-secondary)]">
                  Pretrained base CLIP ViT-B/32 (~151.3M frozen parameters) remained untouched while verifying residual projection gradients &amp; native PyTorch LoRA checkpoint parity.
                </p>
              </div>
            </div>

            {Array.isArray(promotion.reasons) && promotion.reasons.length > 0 ? (
              <div className="rounded border border-[var(--warning)]/35 bg-[var(--warning-muted)] p-3 text-xs">
                <p className="font-semibold text-[var(--text-primary)]">
                  Why the adapted smoke checkpoint was rejected cleanly:
                </p>
                <ul className="mt-1 list-disc pl-5 text-[var(--text-secondary)]">
                  {(promotion.reasons as string[]).map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>
            ) : null}

            {/* Before vs After Validation / Test Metrics */}
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
              {(
                [
                  ["val_before", "Val Before"],
                  ["val_after", "Val After"],
                  ["test_before", "Test Before"],
                  ["test_after", "Test After"],
                ] as const
              ).map(([key, title]) => {
                const block = (expMetrics[key] as Record<string, number | null> | undefined) ?? {};
                return (
                  <div
                    key={key}
                    className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-3 space-y-1 font-mono tabular-nums"
                  >
                    <span className="block font-sans text-[11px] font-semibold text-[var(--text-secondary)]">
                      {title}
                    </span>
                    <p>loss: {formatScore(block.loss ?? null, 4)}</p>
                    <p>MRR@5: {formatScore(block["mrr@5"] ?? null, 4)}</p>
                    <p>margin: {formatScore(block.pos_neg_margin ?? null, 4)}</p>
                  </div>
                );
              })}
            </div>

            {chartData.length > 0 ? (
              <div>
                <h4 className="mb-2 text-xs font-semibold text-[var(--text-secondary)]">
                  Smoke Run Epoch History (Synthetic Unseen-Media Split)
                </h4>
                <TrainingLossChart data={chartData} />
              </div>
            ) : null}

            {Object.keys(loraProbe).length > 0 ? (
              <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-3 text-xs">
                <p className="font-semibold text-[var(--text-primary)]">
                  Native PyTorch LoRA Probe (Single Self-Attention Block, No PEFT Installed)
                </p>
                <p className="mt-1 font-mono text-[11px] text-[var(--text-secondary)] tabular-nums">
                  matching CLIP layers: {String(loraProbe.full_clip_matching_layers_count ?? 48)} ·
                  probe trainable params: {String(loraProbe.probe_trainable_params ?? 12288)} ·
                  probe frozen params: {String(loraProbe.probe_frozen_params ?? 2362368)} ·
                  grad norm: {formatScore(Number(loraProbe.lora_grad_norm ?? 0), 4)}
                </p>
              </div>
            ) : null}
          </Panel>
        </div>
      ) : null}
    </div>
  );
}

