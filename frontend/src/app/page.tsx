"use client";

import * as React from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Database,
  LayoutGrid,
  List,
  Search as SearchIcon,
  Upload,
} from "lucide-react";
import { motion } from "motion/react";
import { api } from "@/lib/api/endpoints";
import { resolveMediaUrl } from "@/lib/api/client";
import { formatDurationMs } from "@/lib/formatting/format";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import { SearchComposer } from "@/components/search/SearchComposer";
import { SearchResultCard } from "@/components/search/SearchResultCard";
import { ResultDetailDrawer } from "@/components/search/ResultDetailDrawer";
import { Panel, StatusPill } from "@/components/ui/primitives";
import { EmptyState, ErrorBanner, SkeletonBlock } from "@/components/ui/states";
import type {
  UnifiedSearchRequest,
  UnifiedSearchResponseData,
  UnifiedSearchResultOut,
} from "@/types/api";

function SearchWorkspaceInner() {
  const searchParams = useSearchParams();
  const composer = useWorkspaceStore((s) => s.composer);
  const resultViewMode = useWorkspaceStore((s) => s.resultViewMode);
  const updateComposer = useWorkspaceStore((s) => s.updateComposer);
  const setReference = useWorkspaceStore((s) => s.setReference);
  const setResultViewMode = useWorkspaceStore((s) => s.setResultViewMode);
  const addRecentSearch = useWorkspaceStore((s) => s.addRecentSearch);

  const [selectedHit, setSelectedHit] = React.useState<UnifiedSearchResultOut | null>(null);
  const [searchResult, setSearchResult] = React.useState<UnifiedSearchResponseData | null>(null);
  const [lastRequestId, setLastRequestId] = React.useState<string | null>(null);
  const [slowHintVisible, setSlowHintVisible] = React.useState(false);
  const abortRef = React.useRef<AbortController | null>(null);

  const capsQuery = useQuery({
    queryKey: ["search", "capabilities"],
    queryFn: ({ signal }) => api.getSearchCapabilities(signal),
  });

  const profilesQuery = useQuery({
    queryKey: ["search", "profiles"],
    queryFn: ({ signal }) => api.getSearchProfiles(signal),
  });

  const datasetsQuery = useQuery({
    queryKey: ["datasets", "list"],
    queryFn: () => api.listDatasets(100, 0),
  });

  // Handle URL deep-links from /library/[id] or /datasets/[id]
  React.useEffect(() => {
    const refMediaId = searchParams.get("refMediaId");
    const datasetId = searchParams.get("datasetId");
    const modeParam = searchParams.get("mode");
    const targetParam = searchParams.get("target");

    if (datasetId) {
      updateComposer({ datasetId });
    }
    if (modeParam) {
      updateComposer({ mode: modeParam as typeof composer.mode });
    }
    if (targetParam) {
      updateComposer({ target: targetParam as typeof composer.target });
    }
    if (refMediaId) {
      void api
        .getMedia(refMediaId)
        .then((asset) => {
          setReference({
            kind: "media",
            id: asset.id,
            label: asset.original_filename,
            thumbnailUrl: resolveMediaUrl(asset.thumbnail_url || asset.content_url),
          });
        })
        .catch(() => {});
    }
    // Run only when query string changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams]);

  const searchMutation = useMutation({
    onMutate: () => {
      setSlowHintVisible(false);
    },
    mutationFn: async () => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;

      if (composer.reference?.kind === "upload" && composer.reference.file) {
        const fd = new FormData();
        fd.append("file", composer.reference.file);
        fd.append("mode", composer.mode);
        fd.append("target", composer.target);
        if (composer.query.trim()) fd.append("query", composer.query.trim());
        if (composer.sourceDescription.trim()) {
          fd.append("source_description", composer.sourceDescription.trim());
        }
        if (composer.reference.cropBox) {
          const [x1, y1, x2, y2] = composer.reference.cropBox;
          fd.append("crop_x1", String(x1));
          fd.append("crop_y1", String(y1));
          fd.append("crop_x2", String(x2));
          fd.append("crop_y2", String(y2));
        }
        if (composer.positiveConcepts.length > 0) {
          fd.append("positive_concepts_json", JSON.stringify(composer.positiveConcepts));
        }
        if (composer.negativeConcepts.length > 0) {
          fd.append("negative_concepts_json", JSON.stringify(composer.negativeConcepts));
        }
        if (composer.excludeClassLabels.length > 0) {
          fd.append("exclude_class_labels_json", JSON.stringify(composer.excludeClassLabels));
        }
        if (composer.spatialConstraints.length > 0) {
          fd.append("spatial_constraints_json", JSON.stringify(composer.spatialConstraints));
        }
        fd.append("image_weight", String(composer.imageWeight));
        fd.append("text_weight", String(composer.textWeight));
        fd.append("composition_strategy", composer.compositionStrategy);
        if (composer.datasetId) fd.append("dataset_id", composer.datasetId);
        fd.append("top_k", String(composer.topK));
        fd.append("group_by_parent_image", String(composer.groupByParentImage));
        fd.append("allow_stale", String(composer.allowStale));
        fd.append("explain", String(composer.explain));
        return api.unifiedSearchUpload(fd, ctrl.signal);
      }

      const payload: UnifiedSearchRequest = {
        mode: composer.mode,
        target: composer.target,
        query: composer.query.trim() || null,
        reference_media_id:
          composer.reference?.kind === "media" ? (composer.reference.id ?? null) : null,
        reference_region_id:
          composer.reference?.kind === "region" ? (composer.reference.id ?? null) : null,
        reference_frame_id:
          composer.reference?.kind === "frame" ? (composer.reference.id ?? null) : null,
        source_description: composer.sourceDescription.trim() || null,
        positive_concepts: composer.positiveConcepts,
        negative_concepts: composer.negativeConcepts,
        exclude_class_labels: composer.excludeClassLabels,
        spatial_constraints: composer.spatialConstraints,
        require_spatial_satisfaction: composer.requireSpatialSatisfaction,
        group_by_parent_image: composer.groupByParentImage,
        image_weight: composer.imageWeight,
        text_weight: composer.textWeight,
        negative_weight: composer.negativeWeight,
        composition_strategy: composer.compositionStrategy,
        video_score_aggregation:
          composer.mode === "video" || composer.target.startsWith("video")
            ? composer.videoScoreAggregation
            : null,
        dataset_id: composer.datasetId || null,
        profile: composer.profile || null,
        top_k: composer.topK,
        enable_diversity: composer.enableDiversity,
        enable_no_match_threshold: composer.enableNoMatchThreshold,
        allow_stale: composer.allowStale,
        explain: composer.explain,
      };
      return api.unifiedSearch(payload, ctrl.signal);
    },
    onSuccess: (envelope) => {
      setSearchResult(envelope.data);
      setLastRequestId(envelope.request_id);
      addRecentSearch({
        id: envelope.request_id || `${Date.now()}`,
        query: composer.query.trim() || composer.reference?.label || composer.mode,
        mode: composer.mode,
        target: composer.target,
        timestampIso: envelope.timestamp,
      });
    },
    onSettled: () => {
      setSlowHintVisible(false);
    },
  });

  React.useEffect(() => {
    if (!searchMutation.isPending) return;
    const timer = window.setTimeout(() => setSlowHintVisible(true), 1100);
    return () => window.clearTimeout(timer);
  }, [searchMutation.isPending]);

  const totalIndexedVectors = Object.values(
    capsQuery.data?.indexed_vectors_by_domain ?? {},
  ).reduce((acc, v) => acc + v, 0);

  const handleUseHitAsReference = (hit: UnifiedSearchResultOut) => {
    if (hit.result_type === "region") {
      setReference({
        kind: "region",
        id: hit.region_id,
        label: `${hit.display_title} [${hit.object_class}]`,
        thumbnailUrl: resolveMediaUrl(hit.thumbnail_url || hit.content_url),
      });
      updateComposer({ mode: "object", target: "region" });
    } else if (hit.result_type === "video_frame" && hit.frame_id) {
      setReference({
        kind: "frame",
        id: hit.frame_id,
        label: hit.display_title,
        thumbnailUrl: resolveMediaUrl(hit.frame_thumbnail_url || hit.thumbnail_url),
      });
      updateComposer({ mode: "video", target: "video_frame" });
    } else {
      setReference({
        kind: "media",
        id: hit.parent_media_id,
        label: hit.display_title,
        thumbnailUrl: resolveMediaUrl(hit.thumbnail_url || hit.content_url),
      });
      if (composer.mode === "lexical") {
        updateComposer({ mode: "semantic" });
      }
    }
  };

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <SearchComposer
        capabilities={capsQuery.data}
        profiles={profilesQuery.data}
        datasets={datasetsQuery.data?.items ?? []}
        isSearching={searchMutation.isPending}
        onSubmitSearch={() => searchMutation.mutate()}
        onCancelSearch={() => abortRef.current?.abort()}
      />

      {capsQuery.isError ? <ErrorBanner error={capsQuery.error} onRetry={() => capsQuery.refetch()} /> : null}
      {searchMutation.isError ? (
        <ErrorBanner error={searchMutation.error} onRetry={() => searchMutation.mutate()} />
      ) : null}

      {searchMutation.isPending ? (
        <div className="space-y-3" aria-live="polite">
          {slowHintVisible ? (
            <Panel className="border-[var(--accent)]/35 bg-[var(--accent-muted)] px-4 py-2.5 text-xs text-[var(--text-primary)]">
              Running local CLIP / hybrid retrieval. Cold model initialization takes a few seconds on CPU before subsequent searches run rapidly.
            </Panel>
          ) : null}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
            {Array.from({ length: 4 }).map((_, idx) => (
              <SkeletonBlock key={idx} className="h-52" />
            ))}
          </div>
        </div>
      ) : searchResult ? (
        <section aria-label="Search results" className="space-y-3">
          {/* Result Summary Header */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-[var(--text-primary)] tabular-nums">
                {searchResult.result_count} result{searchResult.result_count === 1 ? "" : "s"}
              </span>
              <StatusPill tone="accent">
                {searchResult.resolved_mode} → {searchResult.resolved_target}
              </StatusPill>
              <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                strategy: {searchResult.applied_strategy}
              </span>
              {searchResult.profile_applied ? (
                <span className="font-mono text-[11px] text-[var(--text-muted)]">
                  profile: {searchResult.profile_applied}
                </span>
              ) : null}
              {searchResult.execution_timing_ms?.total_ms != null ? (
                <span className="font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
                  {formatDurationMs(searchResult.execution_timing_ms.total_ms)}
                </span>
              ) : null}
            </div>

            <div className="flex items-center gap-2">
              {lastRequestId ? (
                <span className="hidden font-mono text-[10px] text-[var(--text-muted)] xl:inline">
                  req: {lastRequestId.slice(0, 8)}
                </span>
              ) : null}
              <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-app)] p-0.5">
                <button
                  type="button"
                  aria-label="Grid result view"
                  aria-pressed={resultViewMode === "grid"}
                  onClick={() => setResultViewMode("grid")}
                  className={`rounded p-1 cursor-pointer ${
                    resultViewMode === "grid"
                      ? "bg-[var(--bg-elevated)] text-[var(--text-primary)]"
                      : "text-[var(--text-muted)]"
                  }`}
                >
                  <LayoutGrid className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  aria-label="List result view"
                  aria-pressed={resultViewMode === "list"}
                  onClick={() => setResultViewMode("list")}
                  className={`rounded p-1 cursor-pointer ${
                    resultViewMode === "list"
                      ? "bg-[var(--bg-elevated)] text-[var(--text-primary)]"
                      : "text-[var(--text-muted)]"
                  }`}
                >
                  <List className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>

          {searchResult.fallback_reasons.length > 0 ? (
            <p className="text-xs text-[var(--text-secondary)]">
              Routing note: {searchResult.fallback_reasons.join(" ")}
            </p>
          ) : null}

          {searchResult.warnings.length > 0 ? (
            <div className="rounded-md border border-[var(--warning)]/35 bg-[var(--warning-muted)] px-3 py-2 text-xs text-[var(--warning)]">
              {searchResult.warnings.join(" | ")}
            </div>
          ) : null}

          <p className="text-[11px] text-[var(--text-muted)]">
            {searchResult.score_semantics}
          </p>

          {searchResult.results.length === 0 ? (
            <EmptyState
              icon={SearchIcon}
              title="No indexed results matched this query"
              description="Try relaxing negative preferences, broadening terms, enabling stale index search in Options, or verifying indexes exist for this target domain."
              actionLabel={composer.allowStale ? "Switch to Auto mode" : "Enable allow stale"}
              onAction={() => {
                if (!composer.allowStale) {
                  updateComposer({ allowStale: true });
                } else {
                  updateComposer({ mode: "auto", min_score: undefined } as Partial<typeof composer>);
                }
              }}
            />
          ) : (
            <motion.div
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.16 }}
              className={
                resultViewMode === "grid"
                  ? "grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4"
                  : "space-y-2.5"
              }
            >
              {searchResult.results.map((hit) => (
                <SearchResultCard
                  key={`${hit.result_type}-${hit.result_id}-${hit.rank}`}
                  hit={hit}
                  viewMode={resultViewMode}
                  selected={
                    selectedHit?.result_id === hit.result_id &&
                    selectedHit?.result_type === hit.result_type
                  }
                  onSelect={(item) => setSelectedHit(item)}
                  onSearchSimilar={handleUseHitAsReference}
                />
              ))}
            </motion.div>
          )}
        </section>
      ) : (
        <section className="grid gap-4 md:grid-cols-3">
          <Panel className="p-4">
            <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
              <Database className="h-4 w-4 text-[var(--accent)]" />
              Local Vector Inventory
            </div>
            {capsQuery.isLoading ? (
              <SkeletonBlock className="h-14" />
            ) : totalIndexedVectors === 0 ? (
              <div className="space-y-2 text-xs text-[var(--text-secondary)]">
                <p>No vectors are currently built in active local indexes.</p>
                <div className="flex flex-wrap gap-2">
                  <Link
                    href="/library"
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-2.5 py-1 text-xs font-medium text-[var(--text-primary)]"
                  >
                    <Upload className="h-3 w-3" />
                    Upload & Process Media
                  </Link>
                  <Link
                    href="/indexes"
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-subtle)] px-2.5 py-1 text-xs text-[var(--text-secondary)]"
                  >
                    Inspect Indexes
                  </Link>
                </div>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2 text-xs">
                {Object.entries(capsQuery.data?.indexed_vectors_by_domain ?? {}).map(([dom, cnt]) => (
                  <div
                    key={dom}
                    className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] px-2.5 py-1.5"
                  >
                    <span className="block text-[10px] text-[var(--text-muted)]">{dom}</span>
                    <span className="font-mono font-semibold tabular-nums">{cnt}</span>
                  </div>
                ))}
              </div>
            )}
          </Panel>

          <Panel className="p-4 md:col-span-2">
            <p className="text-xs font-semibold text-[var(--text-primary)]">
              Active Engine Capabilities & Scientific Boundaries
            </p>
            <ul className="mt-2 space-y-1 text-xs text-[var(--text-secondary)]">
              {(capsQuery.data?.limitations ?? [
                "Offline CLIP ViT-B/32 & RT-DETR R18vd inference executes strictly on local CPU via exact NumPy indexes.",
                "Similarity scores are uncalibrated ranking signals rather than calibrated match probabilities.",
                "2D spatial constraints evaluate image bounding boxes without 3D depth estimation.",
              ]).map((lim, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-[var(--text-muted)]" />
                  <span>{lim}</span>
                </li>
              ))}
            </ul>
          </Panel>
        </section>
      )}

      <ResultDetailDrawer
        key={selectedHit ? `${selectedHit.result_type}-${selectedHit.result_id}` : "closed"}
        hit={selectedHit}
        responseMeta={searchResult}
        onClose={() => setSelectedHit(null)}
        onSearchSimilar={handleUseHitAsReference}
        onSearchRegion={(regionId, label, thumbUrl) => {
          setReference({
            kind: "region",
            id: regionId,
            label,
            thumbnailUrl: thumbUrl || undefined,
          });
          updateComposer({ mode: "object", target: "region" });
        }}
      />
    </div>
  );
}

export default function SearchPage() {
  return (
    <React.Suspense fallback={<SkeletonBlock className="h-64" />}>
      <SearchWorkspaceInner />
    </React.Suspense>
  );
}

