"use client";

import * as React from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  CheckCircle2,
  Layers,
  Plus,
  RefreshCw,
  ShieldCheck,
  Trash2,
  Wrench,
} from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { formatUtcDate } from "@/lib/formatting/format";
import { createIndexSchema } from "@/lib/validation/schemas";
import {
  Button,
  Dialog,
  DialogContent,
  DialogTrigger,
  Input,
  Panel,
  Select,
  StatusPill,
} from "@/components/ui/primitives";
import { EmptyState, ErrorBanner, SkeletonBlock } from "@/components/ui/states";
import type { IndexDomainType, VectorIndexOperationData, VectorIndexOut } from "@/types/api";

function indexTone(status: string): "success" | "warning" | "error" | "accent" | "neutral" {
  switch (status) {
    case "ready":
      return "success";
    case "stale":
    case "unbuilt":
      return "warning";
    case "building":
      return "accent";
    case "failed":
    case "corrupted":
      return "error";
    default:
      return "neutral";
  }
}

export default function IndexesPage() {
  const queryClient = useQueryClient();
  const [createOpen, setCreateOpen] = React.useState(false);
  const [deleteTarget, setDeleteTarget] = React.useState<VectorIndexOut | null>(null);
  const [opFeedback, setOpFeedback] = React.useState<VectorIndexOperationData | null>(null);
  const [formState, setFormState] = React.useState({
    index_name: "",
    index_domain: "image" as IndexDomainType,
    scope_type: "global" as "global" | "dataset",
    dataset_id: "",
    backend_preference: "numpy" as "auto" | "numpy",
  });
  const [formError, setFormError] = React.useState<string | null>(null);

  const indexesQuery = useQuery({
    queryKey: ["indexes", "list"],
    queryFn: api.listIndexes,
  });

  const lexicalQuery = useQuery({
    queryKey: ["lexical", "status"],
    queryFn: api.getLexicalStatus,
  });

  const datasetsQuery = useQuery({
    queryKey: ["datasets", "list"],
    queryFn: () => api.listDatasets(100, 0),
  });

  const refreshAll = () => {
    void queryClient.invalidateQueries({ queryKey: ["indexes"] });
    void queryClient.invalidateQueries({ queryKey: ["lexical"] });
    void queryClient.invalidateQueries({ queryKey: ["search", "capabilities"] });
  };

  const createMutation = useMutation({
    mutationFn: api.createIndex,
    onSuccess: () => {
      setCreateOpen(false);
      setFormState({
        index_name: "",
        index_domain: "image",
        scope_type: "global",
        dataset_id: "",
        backend_preference: "numpy",
      });
      refreshAll();
    },
  });

  const indexOpMutation = useMutation({
    mutationFn: async ({
      action,
      id,
    }: {
      action: "build" | "sync" | "rebuild" | "verify";
      id: string;
    }) => {
      if (action === "build") return api.buildIndex(id);
      if (action === "sync") return api.syncIndex(id);
      if (action === "rebuild") return api.rebuildIndex(id);
      return api.verifyIndex(id);
    },
    onSuccess: (res) => {
      setOpFeedback(res);
      refreshAll();
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => api.deleteIndex(id),
    onSuccess: () => {
      setDeleteTarget(null);
      refreshAll();
    },
  });

  const lexicalRebuildMutation = useMutation({
    mutationFn: () => api.rebuildLexical(false),
    onSuccess: refreshAll,
  });

  const lexicalVerifyMutation = useMutation({
    mutationFn: () => api.verifyLexical(),
    onSuccess: refreshAll,
  });

  const handleCreate = (ev: React.FormEvent) => {
    ev.preventDefault();
    const parsed = createIndexSchema.safeParse(formState);
    if (!parsed.success) {
      setFormError(parsed.error.issues[0]?.message ?? "Invalid index configuration.");
      return;
    }
    setFormError(null);
    createMutation.mutate({
      ...parsed.data,
      dataset_id: parsed.data.scope_type === "dataset" ? parsed.data.dataset_id || null : null,
    });
  };

  const vectorItems = indexesQuery.data?.items ?? [];

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-[var(--text-primary)]">
            Vector &amp; Lexical Indexes
          </h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Manage isolated domain indexes (<code className="font-mono">image</code>,{" "}
            <code className="font-mono">region</code>,{" "}
            <code className="font-mono">video_frame</code>,{" "}
            <code className="font-mono">video_segment</code>) backed locally by exact Float32 NumPy search (FAISS unavailable under current disk limits).
          </p>
        </div>

        <Dialog open={createOpen} onOpenChange={setCreateOpen}>
          <DialogTrigger asChild>
            <Button size="md" variant="primary">
              <Plus className="h-4 w-4" />
              New Vector Index
            </Button>
          </DialogTrigger>
          <DialogContent
            title="Create Domain Vector Index"
            description="Vector indexes strictly isolate model revisions and domains (`NumpyExactIndex` active; FAISS currently disabled)."
          >
            <form onSubmit={handleCreate} className="space-y-3 text-xs">
              <div>
                <label className="mb-1 block text-[var(--text-secondary)]">Index Name *</label>
                <Input
                  value={formState.index_name}
                  onChange={(e) => setFormState((s) => ({ ...s, index_name: e.target.value }))}
                  placeholder="e.g. global_clip_vit_b32"
                />
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-[var(--text-secondary)]">Domain</label>
                  <Select
                    value={formState.index_domain}
                    onChange={(e) =>
                      setFormState((s) => ({
                        ...s,
                        index_domain: e.target.value as IndexDomainType,
                      }))
                    }
                    className="w-full text-xs"
                  >
                    <option value="image">image</option>
                    <option value="region">region</option>
                    <option value="video_frame">video_frame</option>
                    <option value="video_segment">video_segment</option>
                  </Select>
                </div>
                <div>
                  <label className="mb-1 block text-[var(--text-secondary)]">Scope</label>
                  <Select
                    value={formState.scope_type}
                    onChange={(e) =>
                      setFormState((s) => ({
                        ...s,
                        scope_type: e.target.value as "global" | "dataset",
                      }))
                    }
                    className="w-full text-xs"
                  >
                    <option value="global">global</option>
                    <option value="dataset">dataset</option>
                  </Select>
                </div>
              </div>
              {formState.scope_type === "dataset" ? (
                <div>
                  <label className="mb-1 block text-[var(--text-secondary)]">Target Dataset</label>
                  <Select
                    value={formState.dataset_id}
                    onChange={(e) => setFormState((s) => ({ ...s, dataset_id: e.target.value }))}
                    className="w-full text-xs"
                  >
                    <option value="">Choose dataset...</option>
                    {(datasetsQuery.data?.items ?? []).map((ds) => (
                      <option key={ds.id} value={ds.id}>
                        {ds.name}
                      </option>
                    ))}
                  </Select>
                </div>
              ) : null}
              {formError ? <p className="text-[var(--error)]">{formError}</p> : null}
              {createMutation.isError ? <ErrorBanner error={createMutation.error} /> : null}
              <div className="flex justify-end gap-2 pt-2">
                <Button variant="secondary" onClick={() => setCreateOpen(false)}>
                  Cancel
                </Button>
                <Button type="submit" disabled={createMutation.isPending}>
                  Create Index
                </Button>
              </div>
            </form>
          </DialogContent>
        </Dialog>
      </div>

      {/* Stale Explanation Note */}
      <Panel className="bg-[var(--bg-sidebar)] p-3.5 text-xs text-[var(--text-secondary)]">
        <strong className="text-[var(--text-primary)]">Why do indexes turn stale?</strong>{" "}
        Deleting media assets, generating new embeddings, detecting objects, or adding captions changes SQLite state relative to serialized <code className="font-mono">.npy</code> index generations or FTS5 rows. Run <strong>Sync</strong> to apply incremental updates safely without full rebuilds, or <strong>Rebuild</strong> / <strong>Verify</strong> to recover corrupted artifacts.
      </Panel>

      {indexOpMutation.isError ? <ErrorBanner error={indexOpMutation.error} /> : null}

      {opFeedback ? (
        <Panel className="border-[var(--success)]/35 bg-[var(--success-muted)] p-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-medium text-[var(--text-primary)]">
              <CheckCircle2 className="h-4 w-4 text-[var(--success)]" />
              {opFeedback.index.index_name}: status={opFeedback.index.status} · vectors=
              {opFeedback.index.vector_count} · +{opFeedback.added_count} / ~
              {opFeedback.updated_count} / -{opFeedback.removed_count}
              {opFeedback.integrity_ok != null
                ? ` · integrity=${opFeedback.integrity_ok ? "OK" : "FAILED"}`
                : ""}
            </span>
            <button
              type="button"
              onClick={() => setOpFeedback(null)}
              className="text-[11px] text-[var(--text-secondary)] hover:underline cursor-pointer"
            >
              Dismiss
            </button>
          </div>
        </Panel>
      ) : null}

      {/* Domain Vector Indexes */}
      {indexesQuery.isError ? (
        <ErrorBanner error={indexesQuery.error} onRetry={() => indexesQuery.refetch()} />
      ) : indexesQuery.isLoading ? (
        <SkeletonBlock className="h-48" />
      ) : vectorItems.length === 0 ? (
        <EmptyState
          icon={Layers}
          title="No vector indexes created yet"
          description="Create a vector index or process media with 'Create missing indexes' enabled to build persistent retrieval indexes."
          actionLabel="Create index"
          onAction={() => setCreateOpen(true)}
        />
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {vectorItems.map((idx) => (
            <Panel key={idx.id} className="flex flex-col justify-between gap-3 p-4">
              <div className="space-y-2">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                      {idx.index_name}
                    </h3>
                    <p className="font-mono text-[11px] text-[var(--text-muted)]">
                      {idx.index_domain} · {idx.scope_type} · backend={idx.backend_type}
                    </p>
                  </div>
                  <StatusPill tone={indexTone(idx.status)}>{idx.status}</StatusPill>
                </div>

                <dl className="grid grid-cols-2 gap-y-1 text-xs">
                  <dt className="text-[var(--text-muted)]">Vectors / Dim</dt>
                  <dd className="font-mono tabular-nums">
                    {idx.vector_count} ({idx.embedding_dimension}d {idx.similarity_metric})
                  </dd>
                  <dt className="text-[var(--text-muted)]">Model</dt>
                  <dd className="truncate font-mono text-[11px]">{idx.model_identifier ?? idx.model_id}</dd>
                  <dt className="text-[var(--text-muted)]">Generation</dt>
                  <dd className="font-mono text-[11px]">{idx.active_generation ?? "unbuilt"}</dd>
                  <dt className="text-[var(--text-muted)]">Verified</dt>
                  <dd>{formatUtcDate(idx.last_verified_at || idx.last_built_at)}</dd>
                </dl>

                {idx.error_summary ? (
                  <p className="rounded border border-[var(--error)]/30 bg-[var(--error-muted)] p-2 font-mono text-[11px] text-[var(--error)]">
                    {idx.error_summary}
                  </p>
                ) : null}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-3">
                <div className="flex flex-wrap gap-1.5">
                  {idx.status === "unbuilt" ? (
                    <Button
                      size="sm"
                      variant="primary"
                      disabled={indexOpMutation.isPending}
                      onClick={() => indexOpMutation.mutate({ action: "build", id: idx.id })}
                    >
                      Build
                    </Button>
                  ) : (
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={indexOpMutation.isPending}
                      onClick={() => indexOpMutation.mutate({ action: "sync", id: idx.id })}
                    >
                      <RefreshCw className="h-3 w-3" />
                      Sync
                    </Button>
                  )}
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={indexOpMutation.isPending}
                    onClick={() => indexOpMutation.mutate({ action: "rebuild", id: idx.id })}
                  >
                    <Wrench className="h-3 w-3" />
                    Rebuild
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={indexOpMutation.isPending}
                    onClick={() => indexOpMutation.mutate({ action: "verify", id: idx.id })}
                  >
                    <ShieldCheck className="h-3 w-3" />
                    Verify
                  </Button>
                </div>

                <Button
                  size="sm"
                  variant="ghost"
                  aria-label={`Delete index ${idx.index_name}`}
                  onClick={() => setDeleteTarget(idx)}
                >
                  <Trash2 className="h-3.5 w-3.5 text-[var(--error)]" />
                </Button>
              </div>
            </Panel>
          ))}
        </div>
      )}

      {/* SQLite FTS5 Lexical Index Section */}
      <Panel className="p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Sparse Lexical Index (SQLite FTS5 / BM25)
            </h3>
            <p className="text-xs text-[var(--text-secondary)]">
              Indexes filenames, dataset names, verified captions, and video metadata locally for exact keyword and hybrid fusion retrieval.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              disabled={lexicalRebuildMutation.isPending}
              onClick={() => lexicalRebuildMutation.mutate()}
            >
              <RefreshCw className="h-3 w-3" />
              Sync / Rebuild Lexical
            </Button>
            <Button
              size="sm"
              variant="ghost"
              disabled={lexicalVerifyMutation.isPending}
              onClick={() => lexicalVerifyMutation.mutate()}
            >
              <ShieldCheck className="h-3 w-3" />
              Verify FTS5
            </Button>
          </div>
        </div>

        {lexicalQuery.data ? (
          <div className="grid gap-3 text-xs sm:grid-cols-4">
            <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-2.5">
              <span className="block text-[10px] text-[var(--text-muted)]">Backend / Status</span>
              <div className="mt-0.5 flex items-center gap-1.5">
                <span className="font-mono">{lexicalQuery.data.backend_type}</span>
                <StatusPill tone={indexTone(lexicalQuery.data.status)}>
                  {lexicalQuery.data.status}
                </StatusPill>
              </div>
            </div>
            <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-2.5">
              <span className="block text-[10px] text-[var(--text-muted)]">Documents / Media</span>
              <span className="font-mono font-semibold tabular-nums">
                {lexicalQuery.data.total_documents} / {lexicalQuery.data.ready_media_count} ready
              </span>
            </div>
            <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-2.5">
              <span className="block text-[10px] text-[var(--text-muted)]">FTS5 Compiled</span>
              <span className="font-mono">
                {lexicalQuery.data.fts5_compiled ? "true" : "false (fallback)"}
              </span>
            </div>
            <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] p-2.5">
              <span className="block text-[10px] text-[var(--text-muted)]">Tokenizer</span>
              <span className="font-mono">{lexicalQuery.data.tokenizer_name}</span>
            </div>
          </div>
        ) : null}

        {lexicalVerifyMutation.data ? (
          <p className="text-xs text-[var(--text-secondary)]">
            Verify result: integrity={lexicalVerifyMutation.data.integrity_ok ? "OK" : "ISSUES FOUND"}
            {lexicalVerifyMutation.data.issues.length > 0
              ? ` (${lexicalVerifyMutation.data.issues.join("; ")})`
              : ""}
          </p>
        ) : null}
      </Panel>

      <Dialog open={Boolean(deleteTarget)} onOpenChange={(o) => !o && setDeleteTarget(null)}>
        <DialogContent
          title={`Delete Vector Index "${deleteTarget?.index_name ?? ""}"?`}
          description="Removes index metadata and serialized artifact files cleanly without deleting underlying media embeddings."
        >
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" onClick={() => setDeleteTarget(null)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              disabled={deleteMutation.isPending}
              onClick={() => deleteTarget && deleteMutation.mutate(deleteTarget.id)}
            >
              Confirm Delete Index
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}

