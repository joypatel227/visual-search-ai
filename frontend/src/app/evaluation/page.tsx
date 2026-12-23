"use client";

import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { BarChart3 } from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { formatScore, formatUtcDate, provenanceLabel } from "@/lib/formatting/format";
import {
  StrategyComparisonChart,
  type StrategyMetricDatum,
} from "@/components/visualization/MetricsCharts";
import { Panel, Select, StatusPill } from "@/components/ui/primitives";
import { EmptyState, ErrorBanner, SkeletonBlock } from "@/components/ui/states";

function provenanceTone(prov: string): "success" | "warning" | "accent" | "neutral" {
  if (prov.includes("real")) return "success";
  if (prov.includes("smoke")) return "warning";
  if (prov.includes("synthetic")) return "warning";
  return "accent";
}

function extractStrategyRows(
  strategyMap: Record<string, Record<string, unknown>> | undefined,
): Array<
  StrategyMetricDatum & {
    precision: number;
    recall: number;
    hn_intrusion: number | null;
    nomatch_fpr: number | null;
  }
> {
  if (!strategyMap) return [];
  return Object.entries(strategyMap).map(([name, val]) => {
    const pk = (val.primary_k as Record<string, unknown> | undefined) ?? {};
    const pos = (pk.positive_metrics as Record<string, number> | undefined) ?? {};
    const saf = (pk.safety_and_constraint_metrics as Record<string, number> | undefined) ?? {};
    return {
      strategy: name,
      hit_rate: Number(pos["hit_rate@5"] ?? 0),
      precision: Number(pos["precision@5"] ?? 0),
      recall: Number(pos["recall@5"] ?? 0),
      mrr: Number(pos["mrr@5"] ?? 0),
      ndcg: Number(pos["ndcg@5"] ?? 0),
      map: Number(pos["map@5"] ?? 0),
      hn_intrusion: saf["hard_negative_top1_intrusion_rate"] ?? null,
      nomatch_fpr: saf["no_match_false_positive_rate"] ?? null,
    };
  });
}

export default function EvaluationPage() {
  const [selectedRunId, setSelectedRunId] = React.useState("");
  const [splitScope, setSplitScope] = React.useState<"all" | "heldout">("all");
  const [categoryFilter, setCategoryFilter] = React.useState("");

  const runsQuery = useQuery({
    queryKey: ["evaluation", "runs"],
    queryFn: api.listEvaluationRuns,
  });

  const benchmarksQuery = useQuery({
    queryKey: ["evaluation", "benchmarks"],
    queryFn: api.listEvaluationBenchmarks,
  });

  const runs = runsQuery.data?.items ?? [];
  const defaultRunId =
    selectedRunId ||
    String(
      runs.find((r) => String(r.experiment_name ?? "").includes("phase09"))?.experiment_id ??
        runs[0]?.experiment_id ??
        "",
    );

  const runDetailQuery = useQuery({
    queryKey: ["evaluation", "runs", defaultRunId],
    queryFn: () => api.getEvaluationRun(defaultRunId),
    enabled: Boolean(defaultRunId),
  });

  const detail = runDetailQuery.data;
  const metrics = (detail?.metrics as Record<string, unknown> | undefined) ?? {};
  const manifestSummary = (metrics.manifest_summary as Record<string, unknown> | undefined) ?? {};

  const stratMap =
    splitScope === "heldout"
      ? (metrics.retrieval_strategies_heldout_test as Record<string, Record<string, unknown>>)
      : (metrics.retrieval_strategies_all_queries as Record<string, Record<string, unknown>>);

  const strategyRows = extractStrategyRows(stratMap);
  const perQuery =
    (detail?.per_query as Array<Record<string, unknown>> | undefined) ?? [];

  const filteredQueries = categoryFilter
    ? perQuery.filter((q) => String(q.category) === categoryFilter)
    : perQuery;
  const categories = Array.from(new Set(perQuery.map((q) => String(q.category ?? "unknown"))));

  const detectionEval = metrics.detection_evaluation as Record<string, unknown> | undefined;
  const temporalEval = metrics.temporal_video_evaluation as Record<string, unknown> | undefined;
  const benchmarks = benchmarksQuery.data?.items ?? [];

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-[var(--text-primary)]">
            Evaluation &amp; Benchmarks
          </h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Audit persisted ML experiments and saved local benchmark files. Real-media evaluations are strictly separated from synthetic fixtures and CPU smoke runs.
          </p>
        </div>

        {runs.length > 0 ? (
          <Select
            aria-label="Select evaluation run"
            value={defaultRunId}
            onChange={(e) => setSelectedRunId(e.target.value)}
            className="max-w-xs text-xs"
          >
            {runs.map((r) => (
              <option key={String(r.experiment_id)} value={String(r.experiment_id)}>
                {String(r.experiment_name)} ({provenanceLabel(String(r.provenance_classification ?? ""))})
              </option>
            ))}
          </Select>
        ) : null}
      </div>

      {runsQuery.isError ? (
        <ErrorBanner error={runsQuery.error} onRetry={() => runsQuery.refetch()} />
      ) : null}

      {runsQuery.isLoading ? (
        <SkeletonBlock className="h-64" />
      ) : runs.length === 0 ? (
        <EmptyState
          icon={BarChart3}
          title="No evaluation experiment runs found"
          description="Run the offline evaluation CLI (vsa-eval) to store reproducible metrics under storage/experiments/."
        />
      ) : detail ? (
        <>
          {/* Provenance & Scope Disclosure */}
          <Panel className="border-[var(--warning)]/35 bg-[var(--bg-sidebar)] p-3.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <StatusPill tone={provenanceTone(String(detail.provenance_classification ?? ""))}>
                  {provenanceLabel(String(detail.provenance_classification ?? ""))}
                </StatusPill>
                <span className="font-mono text-[11px] text-[var(--text-primary)]">
                  run: {defaultRunId}
                </span>
                {manifestSummary.total_queries != null ? (
                  <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                    queries={String(manifestSummary.total_queries)} · images=
                    {String(manifestSummary.unique_images ?? "—")} · protocol=
                    {String(manifestSummary.split_protocol ?? "fixed_corpus")}
                  </span>
                ) : null}
              </div>
              <span className="text-[11px] text-[var(--text-muted)]">
                Small-corpus benchmark — measures relative ranking behavior, not universal accuracy.
              </span>
            </div>
          </Panel>

          {/* Retrieval Strategy Comparison */}
          {strategyRows.length > 0 ? (
            <Panel className="p-4 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  Retrieval Strategy Comparison (@K=5)
                </h3>
                <div className="flex items-center gap-2 text-xs">
                  <Select
                    aria-label="Select evaluation split scope"
                    value={splitScope}
                    onChange={(e) => setSplitScope(e.target.value as "all" | "heldout")}
                    className="h-8 text-xs"
                  >
                    <option value="all">All evaluated queries</option>
                    <option value="heldout">Held-out test split only</option>
                  </Select>
                </div>
              </div>

              <StrategyComparisonChart data={strategyRows} />

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-sidebar)] text-[11px] text-[var(--text-muted)] uppercase">
                    <tr>
                      <th className="px-3 py-2">Strategy</th>
                      <th className="px-3 py-2">Hit@5</th>
                      <th className="px-3 py-2">Precision@5</th>
                      <th className="px-3 py-2">Recall@5</th>
                      <th className="px-3 py-2">MRR@5</th>
                      <th className="px-3 py-2">MAP@5</th>
                      <th className="px-3 py-2">nDCG@5</th>
                      <th className="px-3 py-2">HN Top-1</th>
                      <th className="px-3 py-2">No-Match FP</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)] font-mono tabular-nums">
                    {strategyRows.map((row) => (
                      <tr key={row.strategy}>
                        <td className="px-3 py-2 font-sans font-medium text-[var(--text-primary)]">
                          {row.strategy}
                        </td>
                        <td className="px-3 py-2">{formatScore(row.hit_rate)}</td>
                        <td className="px-3 py-2">{formatScore(row.precision)}</td>
                        <td className="px-3 py-2">{formatScore(row.recall)}</td>
                        <td className="px-3 py-2 font-semibold text-[var(--accent)]">
                          {formatScore(row.mrr)}
                        </td>
                        <td className="px-3 py-2">{formatScore(row.map)}</td>
                        <td className="px-3 py-2">{formatScore(row.ndcg)}</td>
                        <td className="px-3 py-2">
                          {row.hn_intrusion != null ? formatScore(row.hn_intrusion) : "—"}
                        </td>
                        <td className="px-3 py-2">
                          {row.nomatch_fpr != null ? formatScore(row.nomatch_fpr) : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          ) : null}

          {/* Detection & Temporal Sub-Evaluations */}
          {(detectionEval || temporalEval) ? (
            <div className="grid gap-4 md:grid-cols-2">
              {detectionEval ? (
                <Panel className="p-4 space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                      Object Detection Evaluation
                    </h3>
                    <StatusPill tone="warning">
                      {provenanceLabel(String(detectionEval.origin ?? "synthetic"))}
                    </StatusPill>
                  </div>
                  <p className="text-[var(--text-secondary)]">{String(detectionEval.note ?? "")}</p>
                </Panel>
              ) : null}

              {temporalEval ? (
                <Panel className="p-4 space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                      Temporal Video Evaluation
                    </h3>
                    <StatusPill tone="warning">
                      {provenanceLabel(String(temporalEval.origin ?? "synthetic"))}
                    </StatusPill>
                  </div>
                  <p className="text-[var(--text-secondary)]">
                    {String(temporalEval.real_video_note ?? "")}
                  </p>
                </Panel>
              ) : null}
            </div>
          ) : null}

          {/* Per-Query Failure & Latency Inspector */}
          {perQuery.length > 0 ? (
            <Panel className="p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  Query-Level Traces ({filteredQueries.length})
                </h3>
                <Select
                  aria-label="Filter query traces by category"
                  value={categoryFilter}
                  onChange={(e) => setCategoryFilter(e.target.value)}
                  className="h-8 text-xs"
                >
                  <option value="">All categories</option>
                  {categories.map((cat) => (
                    <option key={cat} value={cat}>
                      {cat}
                    </option>
                  ))}
                </Select>
              </div>
              <div className="max-h-80 overflow-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 border-b border-[var(--border-subtle)] bg-[var(--bg-sidebar)] text-[11px] text-[var(--text-muted)] uppercase">
                    <tr>
                      <th className="px-3 py-2">Query ID</th>
                      <th className="px-3 py-2">Split</th>
                      <th className="px-3 py-2">Category</th>
                      <th className="px-3 py-2">Hit@5</th>
                      <th className="px-3 py-2">MRR</th>
                      <th className="px-3 py-2">Max Cosine</th>
                      <th className="px-3 py-2">Latency (ms)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)] font-mono tabular-nums">
                    {filteredQueries.map((q, idx) => (
                      <tr
                        key={`${String(q.query_id)}-${idx}`}
                        className={Number(q.hit_rate ?? 0) === 0 ? "bg-[var(--error-muted)]/40" : ""}
                      >
                        <td className="px-3 py-1.5 font-medium text-[var(--text-primary)]">
                          {String(q.query_id)}
                        </td>
                        <td className="px-3 py-1.5">{String(q.split ?? "—")}</td>
                        <td className="px-3 py-1.5 font-sans">{String(q.category ?? "—")}</td>
                        <td className="px-3 py-1.5">{formatScore(Number(q.hit_rate ?? 0), 2)}</td>
                        <td className="px-3 py-1.5">{formatScore(Number(q.mrr ?? 0), 3)}</td>
                        <td className="px-3 py-1.5">
                          {q.max_dense_sim != null ? formatScore(Number(q.max_dense_sim), 4) : "—"}
                        </td>
                        <td className="px-3 py-1.5">
                          {q.latency_ms != null ? Number(q.latency_ms).toFixed(1) : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          ) : null}
        </>
      ) : null}

      {/* Saved Local Benchmarks */}
      <Panel className="p-4 space-y-3">
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">
          Saved Benchmark Artifacts ({benchmarks.length})
        </h3>
        {benchmarks.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)]">No benchmark JSONs stored yet.</p>
        ) : (
          <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
            {benchmarks.map((bm) => {
              const summary = (bm.summary as Record<string, unknown> | undefined) ?? {};
              const ts =
                (summary.evaluated_at_utc as string | undefined) ||
                (summary.benchmarked_at_utc as string | undefined) ||
                (summary.generated_at_utc as string | undefined);
              return (
                <div
                  key={String(bm.filename)}
                  className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-3 text-xs space-y-1.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-mono font-semibold text-[var(--text-primary)]">
                      {String(bm.benchmark_name)}
                    </span>
                    <StatusPill tone={provenanceTone(String(bm.provenance_classification ?? ""))}>
                      {provenanceLabel(String(bm.provenance_classification ?? ""))}
                    </StatusPill>
                  </div>
                  <p className="text-[11px] text-[var(--text-muted)]">
                    {formatUtcDate(ts)} · {String(bm.filename)}
                  </p>
                </div>
              );
            })}
          </div>
        )}
      </Panel>
    </div>
  );
}

