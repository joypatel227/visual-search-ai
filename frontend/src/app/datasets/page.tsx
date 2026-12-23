"use client";

import * as React from "react";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FolderKanban, Plus, Trash2 } from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { formatUtcDate } from "@/lib/formatting/format";
import { createDatasetSchema } from "@/lib/validation/schemas";
import {
  Button,
  Dialog,
  DialogContent,
  DialogTrigger,
  Input,
  Panel,
  Select,
  StatusPill,
  Textarea,
} from "@/components/ui/primitives";
import { EmptyState, ErrorBanner, SkeletonBlock } from "@/components/ui/states";
import type { DatasetOut } from "@/types/api";

export default function DatasetsPage() {
  const queryClient = useQueryClient();
  const [createOpen, setCreateOpen] = React.useState(false);
  const [deleteTarget, setDeleteTarget] = React.useState<DatasetOut | null>(null);
  const [formState, setFormState] = React.useState({
    name: "",
    description: "",
    source: "local",
    dataset_type: "custom" as "custom" | "local_folder" | "caption_manifest" | "mixed",
    license_information: "",
  });
  const [formError, setFormError] = React.useState<string | null>(null);

  const datasetsQuery = useQuery({
    queryKey: ["datasets", "list"],
    queryFn: () => api.listDatasets(100, 0),
  });

  const createMutation = useMutation({
    mutationFn: api.createDataset,
    onSuccess: () => {
      setCreateOpen(false);
      setFormState({
        name: "",
        description: "",
        source: "local",
        dataset_type: "custom",
        license_information: "",
      });
      setFormError(null);
      void queryClient.invalidateQueries({ queryKey: ["datasets"] });
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => api.deleteDataset(id),
    onSuccess: () => {
      setDeleteTarget(null);
      void queryClient.invalidateQueries({ queryKey: ["datasets"] });
    },
  });

  const items = datasetsQuery.data?.items ?? [];

  const handleCreateSubmit = (ev: React.FormEvent) => {
    ev.preventDefault();
    const parsed = createDatasetSchema.safeParse(formState);
    if (!parsed.success) {
      setFormError(parsed.error.issues[0]?.message ?? "Invalid dataset parameters.");
      return;
    }
    setFormError(null);
    createMutation.mutate(parsed.data);
  };

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-[var(--text-primary)]">Datasets</h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Organize media into named splits for batch processing, statistics inspection, and scoped retrieval. Deleting a dataset preserves all shared media assets.
          </p>
        </div>

        <Dialog open={createOpen} onOpenChange={setCreateOpen}>
          <DialogTrigger asChild>
            <Button size="md" variant="primary">
              <Plus className="h-4 w-4" />
              New Dataset
            </Button>
          </DialogTrigger>
          <DialogContent
            title="Create Local Dataset"
            description="Register a new local collection to group media assets without duplicating raw storage."
          >
            <form onSubmit={handleCreateSubmit} className="space-y-3 text-xs">
              <div>
                <label className="mb-1 block font-medium text-[var(--text-secondary)]">
                  Dataset Name *
                </label>
                <Input
                  value={formState.name}
                  onChange={(e) => setFormState((s) => ({ ...s, name: e.target.value }))}
                  placeholder="e.g. office_scenes_v1"
                />
              </div>

              <div>
                <label className="mb-1 block font-medium text-[var(--text-secondary)]">
                  Description
                </label>
                <Textarea
                  rows={2}
                  value={formState.description}
                  onChange={(e) => setFormState((s) => ({ ...s, description: e.target.value }))}
                  placeholder="Collection notes, domain coverage, or annotation guidelines..."
                />
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block font-medium text-[var(--text-secondary)]">
                    Type
                  </label>
                  <Select
                    value={formState.dataset_type}
                    onChange={(e) =>
                      setFormState((s) => ({
                        ...s,
                        dataset_type: e.target.value as typeof formState.dataset_type,
                      }))
                    }
                    className="w-full text-xs"
                  >
                    <option value="custom">Custom</option>
                    <option value="local_folder">Local folder</option>
                    <option value="caption_manifest">Caption manifest</option>
                    <option value="mixed">Mixed</option>
                  </Select>
                </div>
                <div>
                  <label className="mb-1 block font-medium text-[var(--text-secondary)]">
                    License
                  </label>
                  <Input
                    value={formState.license_information}
                    onChange={(e) =>
                      setFormState((s) => ({ ...s, license_information: e.target.value }))
                    }
                    placeholder="e.g. Internal / CC-BY-4.0"
                  />
                </div>
              </div>

              {formError ? <p className="text-[var(--error)]">{formError}</p> : null}
              {createMutation.isError ? <ErrorBanner error={createMutation.error} /> : null}

              <div className="flex justify-end gap-2 pt-2">
                <Button variant="secondary" onClick={() => setCreateOpen(false)}>
                  Cancel
                </Button>
                <Button type="submit" disabled={createMutation.isPending}>
                  {createMutation.isPending ? "Creating..." : "Create Dataset"}
                </Button>
              </div>
            </form>
          </DialogContent>
        </Dialog>
      </div>

      {datasetsQuery.isError ? (
        <ErrorBanner error={datasetsQuery.error} onRetry={() => datasetsQuery.refetch()} />
      ) : null}

      {datasetsQuery.isLoading ? (
        <div className="grid gap-4 md:grid-cols-3">
          {Array.from({ length: 3 }).map((_, i) => (
            <SkeletonBlock key={i} className="h-36" />
          ))}
        </div>
      ) : items.length === 0 ? (
        <EmptyState
          icon={FolderKanban}
          title="No datasets registered yet"
          description="Create a local dataset to group uploaded assets into splits, compute dataset statistics, or scope semantic search queries."
          actionLabel="Create first dataset"
          onAction={() => setCreateOpen(true)}
        />
      ) : (
        <Panel className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-sidebar)] text-[11px] text-[var(--text-muted)] uppercase">
              <tr>
                <th className="px-4 py-2.5">Name</th>
                <th className="px-4 py-2.5">Type</th>
                <th className="px-4 py-2.5">Assets</th>
                <th className="px-4 py-2.5">Source / License</th>
                <th className="px-4 py-2.5">Updated</th>
                <th className="px-4 py-2.5 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {items.map((ds) => (
                <tr key={ds.id} className="hover:bg-[var(--bg-elevated)]/40">
                  <td className="px-4 py-3">
                    <Link
                      href={`/datasets/${ds.id}`}
                      className="font-semibold text-[var(--text-primary)] hover:text-[var(--accent)]"
                    >
                      {ds.name}
                    </Link>
                    {ds.description ? (
                      <p className="mt-0.5 max-w-md truncate text-[11px] text-[var(--text-secondary)]">
                        {ds.description}
                      </p>
                    ) : null}
                  </td>
                  <td className="px-4 py-3">
                    <StatusPill tone="neutral">{ds.dataset_type}</StatusPill>
                  </td>
                  <td className="px-4 py-3 font-mono font-semibold tabular-nums">
                    {ds.asset_count}
                  </td>
                  <td className="px-4 py-3 text-[var(--text-secondary)]">
                    {ds.source}
                    {ds.license_information ? ` · ${ds.license_information}` : ""}
                  </td>
                  <td className="px-4 py-3 text-[var(--text-muted)]">
                    {formatUtcDate(ds.updated_at)}
                  </td>
                  <td className="px-4 py-3 text-right">
                    <div className="inline-flex items-center gap-1.5">
                      <Link
                        href={`/?datasetId=${encodeURIComponent(ds.id)}`}
                        className="rounded border border-[var(--border-subtle)] px-2 py-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      >
                        Search
                      </Link>
                      <Button
                        size="sm"
                        variant="ghost"
                        aria-label={`Delete dataset ${ds.name}`}
                        onClick={() => setDeleteTarget(ds)}
                      >
                        <Trash2 className="h-3.5 w-3.5 text-[var(--error)]" />
                      </Button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      )}

      <Dialog open={Boolean(deleteTarget)} onOpenChange={(o) => !o && setDeleteTarget(null)}>
        <DialogContent
          title={`Delete Dataset "${deleteTarget?.name ?? ""}"?`}
          description="Removes dataset registration and membership links only. Shared underlying media files and embeddings remain intact in your Media Library."
        >
          <div className="space-y-4 text-xs">
            {deleteMutation.isError ? <ErrorBanner error={deleteMutation.error} /> : null}
            <div className="flex justify-end gap-2">
              <Button variant="secondary" onClick={() => setDeleteTarget(null)}>
                Cancel
              </Button>
              <Button
                variant="danger"
                disabled={deleteMutation.isPending}
                onClick={() => deleteTarget && deleteMutation.mutate(deleteTarget.id)}
              >
                {deleteMutation.isPending ? "Deleting..." : "Confirm Delete Dataset"}
              </Button>
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}

