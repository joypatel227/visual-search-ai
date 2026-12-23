"use client";

import * as React from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeft,
  Cpu,
  Edit3,
  Link2Off,
  Plus,
  Search,
} from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { resolveMediaUrl } from "@/lib/api/client";
import { formatBytes } from "@/lib/formatting/format";
import { UploadModal } from "@/components/media/UploadModal";
import {
  Button,
  Dialog,
  DialogContent,
  DialogTrigger,
  Input,
  Panel,
  Select,
  StatusPill,
  Switch,
  Textarea,
} from "@/components/ui/primitives";
import { EmptyState, ErrorBanner, SkeletonBlock } from "@/components/ui/states";
import type { DatasetSplitType } from "@/types/api";

export default function DatasetDetailPage() {
  const params = useParams<{ id: string }>();
  const datasetId = params.id;
  const queryClient = useQueryClient();

  const [splitFilter, setSplitFilter] = React.useState("");
  const [editOpen, setEditOpen] = React.useState(false);
  const [editName, setEditName] = React.useState("");
  const [editDesc, setEditDesc] = React.useState("");
  const [editLicense, setEditLicense] = React.useState("");
  const [processOpen, setProcessOpen] = React.useState(false);
  const [procOpts, setProcOpts] = React.useState({
    generate_embeddings: true,
    detect_objects: false,
    generate_region_embeddings: false,
    process_videos: true,
    sync_indexes: true,
    force: false,
  });
  const [attachMediaId, setAttachMediaId] = React.useState("");
  const [attachSplit, setAttachSplit] = React.useState<DatasetSplitType>("unspecified");
  const [startedJobId, setStartedJobId] = React.useState<string | null>(null);

  const dsQuery = useQuery({
    queryKey: ["datasets", datasetId],
    queryFn: () => api.getDataset(datasetId),
  });

  const assetsQuery = useQuery({
    queryKey: ["datasets", datasetId, "assets", splitFilter],
    queryFn: () => api.listDatasetAssets(datasetId, 100, 0, splitFilter || undefined),
  });

  const allDatasetsQuery = useQuery({
    queryKey: ["datasets", "list"],
    queryFn: () => api.listDatasets(100, 0),
  });

  const libraryMediaQuery = useQuery({
    queryKey: ["media", "attach-candidates"],
    queryFn: () => api.listMedia({ limit: 100, offset: 0 }),
  });

  const handleOpenEdit = (nextOpen: boolean) => {
    if (nextOpen && dsQuery.data?.dataset) {
      setEditName(dsQuery.data.dataset.name);
      setEditDesc(dsQuery.data.dataset.description ?? "");
      setEditLicense(dsQuery.data.dataset.license_information ?? "");
    }
    setEditOpen(nextOpen);
  };

  const updateMutation = useMutation({
    mutationFn: () =>
      api.updateDataset(datasetId, {
        name: editName.trim(),
        description: editDesc.trim() || null,
        license_information: editLicense.trim() || null,
      }),
    onSuccess: () => {
      setEditOpen(false);
      void queryClient.invalidateQueries({ queryKey: ["datasets", datasetId] });
      void queryClient.invalidateQueries({ queryKey: ["datasets", "list"] });
    },
  });

  const attachMutation = useMutation({
    mutationFn: () => api.attachMediaToDataset(datasetId, attachMediaId, attachSplit),
    onSuccess: () => {
      setAttachMediaId("");
      void queryClient.invalidateQueries({ queryKey: ["datasets", datasetId] });
      void queryClient.invalidateQueries({ queryKey: ["datasets", datasetId, "assets"] });
    },
  });

  const detachMutation = useMutation({
    mutationFn: (mediaId: string) => api.detachMediaFromDataset(datasetId, mediaId),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["datasets", datasetId] });
      void queryClient.invalidateQueries({ queryKey: ["datasets", datasetId, "assets"] });
    },
  });

  const processMutation = useMutation({
    mutationFn: () =>
      api.processDataset(datasetId, { ...procOpts, run_in_background: true }),
    onSuccess: (job) => {
      setStartedJobId(job.id);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  if (dsQuery.isLoading) {
    return (
      <div className="mx-auto max-w-[1440px] space-y-4">
        <SkeletonBlock className="h-12 w-72" />
        <SkeletonBlock className="h-64" />
      </div>
    );
  }

  if (dsQuery.isError) {
    return (
      <div className="mx-auto max-w-4xl space-y-4">
        <Link href="/datasets" className="inline-flex items-center gap-1.5 text-xs text-[var(--accent)]">
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Datasets
        </Link>
        <ErrorBanner error={dsQuery.error} onRetry={() => dsQuery.refetch()} />
      </div>
    );
  }

  const { dataset, statistics } = dsQuery.data!;
  const members = assetsQuery.data?.items ?? [];
  const memberMediaIds = new Set(members.map((m) => m.media.id));
  const attachableMedia = (libraryMediaQuery.data?.items ?? []).filter(
    (a) => !memberMediaIds.has(a.id),
  );

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Link
            href="/datasets"
            aria-label="Back to datasets"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <ArrowLeft className="h-4 w-4" />
          </Link>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-lg font-semibold text-[var(--text-primary)]">{dataset.name}</h2>
              <StatusPill tone="neutral">{dataset.dataset_type}</StatusPill>
            </div>
            <p className="text-xs text-[var(--text-secondary)]">
              {dataset.description || "No dataset description"}
              {dataset.license_information ? ` · License: ${dataset.license_information}` : ""}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Link
            href={`/?datasetId=${encodeURIComponent(dataset.id)}`}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--border-strong)]"
          >
            <Search className="h-3.5 w-3.5" />
            Search Dataset
          </Link>

          <Dialog open={editOpen} onOpenChange={handleOpenEdit}>
            <DialogTrigger asChild>
              <Button size="sm" variant="secondary">
                <Edit3 className="h-3.5 w-3.5" />
                Edit Info
              </Button>
            </DialogTrigger>
            <DialogContent title="Edit Dataset Metadata">
              <div className="space-y-3 text-xs">
                <div>
                  <label className="mb-1 block text-[var(--text-secondary)]">Name</label>
                  <Input value={editName} onChange={(e) => setEditName(e.target.value)} />
                </div>
                <div>
                  <label className="mb-1 block text-[var(--text-secondary)]">Description</label>
                  <Textarea
                    rows={2}
                    value={editDesc}
                    onChange={(e) => setEditDesc(e.target.value)}
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[var(--text-secondary)]">License</label>
                  <Input value={editLicense} onChange={(e) => setEditLicense(e.target.value)} />
                </div>
                {updateMutation.isError ? <ErrorBanner error={updateMutation.error} /> : null}
                <div className="flex justify-end gap-2">
                  <Button variant="secondary" onClick={() => setEditOpen(false)}>
                    Cancel
                  </Button>
                  <Button disabled={updateMutation.isPending} onClick={() => updateMutation.mutate()}>
                    Save Changes
                  </Button>
                </div>
              </div>
            </DialogContent>
          </Dialog>

          <Dialog open={processOpen} onOpenChange={setProcessOpen}>
            <DialogTrigger asChild>
              <Button size="sm" variant="secondary">
                <Cpu className="h-3.5 w-3.5" />
                Process All Media
              </Button>
            </DialogTrigger>
            <DialogContent
              title={`Process Dataset: ${dataset.name}`}
              description="Queues a fault-isolated background job processing each ready asset sequentially."
            >
              <div className="space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <span>Generate global CLIP embeddings</span>
                  <Switch
                    checked={procOpts.generate_embeddings}
                    onCheckedChange={(v) => setProcOpts((s) => ({ ...s, generate_embeddings: v }))}
                  />
                </div>
                <div className="flex items-center justify-between">
                  <span>Run RT-DETR object detection</span>
                  <Switch
                    checked={procOpts.detect_objects}
                    onCheckedChange={(v) =>
                      setProcOpts((s) => ({
                        ...s,
                        detect_objects: v,
                        generate_region_embeddings: v ? s.generate_region_embeddings : false,
                      }))
                    }
                  />
                </div>
                <div className="flex items-center justify-between">
                  <span>Generate region embeddings</span>
                  <Switch
                    checked={procOpts.generate_region_embeddings}
                    disabled={!procOpts.detect_objects}
                    onCheckedChange={(v) =>
                      setProcOpts((s) => ({ ...s, generate_region_embeddings: v }))
                    }
                  />
                </div>
                <div className="flex items-center justify-between">
                  <span>Process videos (frames &amp; segments)</span>
                  <Switch
                    checked={procOpts.process_videos}
                    onCheckedChange={(v) => setProcOpts((s) => ({ ...s, process_videos: v }))}
                  />
                </div>
                <div className="flex items-center justify-between">
                  <span>Synchronize domain &amp; lexical indexes</span>
                  <Switch
                    checked={procOpts.sync_indexes}
                    onCheckedChange={(v) => setProcOpts((s) => ({ ...s, sync_indexes: v }))}
                  />
                </div>
                <div className="flex items-center justify-between">
                  <span>Force recompute existing artifacts</span>
                  <Switch
                    checked={procOpts.force}
                    onCheckedChange={(v) => setProcOpts((s) => ({ ...s, force: v }))}
                  />
                </div>

                {processMutation.isError ? <ErrorBanner error={processMutation.error} /> : null}
                {startedJobId ? (
                  <div className="rounded border border-[var(--success)]/35 bg-[var(--success-muted)] p-2.5">
                    <p className="font-medium text-[var(--text-primary)]">
                      Queued dataset job: <code className="font-mono">{startedJobId}</code>
                    </p>
                    <Link
                      href="/processing"
                      className="mt-1 inline-block text-[var(--accent)] hover:underline"
                    >
                      Open Processing Jobs →
                    </Link>
                  </div>
                ) : null}

                <div className="flex justify-end gap-2 pt-2">
                  <Button variant="secondary" onClick={() => setProcessOpen(false)}>
                    Close
                  </Button>
                  <Button disabled={processMutation.isPending} onClick={() => processMutation.mutate()}>
                    Queue Dataset Job
                  </Button>
                </div>
              </div>
            </DialogContent>
          </Dialog>

          <UploadModal
            datasets={allDatasetsQuery.data?.items ?? [dataset]}
            defaultDatasetId={dataset.id}
            onUploaded={() => {
              void queryClient.invalidateQueries({ queryKey: ["datasets", datasetId] });
              void queryClient.invalidateQueries({ queryKey: ["datasets", datasetId, "assets"] });
            }}
          />
        </div>
      </div>

      {/* Dataset Statistics Bar */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
        <Panel className="p-3">
          <span className="block text-[10px] text-[var(--text-muted)] uppercase">Memberships</span>
          <span className="font-mono text-base font-semibold tabular-nums">
            {statistics.total_dataset_memberships}
          </span>
        </Panel>
        <Panel className="p-3">
          <span className="block text-[10px] text-[var(--text-muted)] uppercase">Unique Files</span>
          <span className="font-mono text-base font-semibold tabular-nums">
            {statistics.unique_images}
          </span>
        </Panel>
        <Panel className="p-3">
          <span className="block text-[10px] text-[var(--text-muted)] uppercase">Captions</span>
          <span className="font-mono text-base font-semibold tabular-nums">
            {statistics.caption_count}
          </span>
        </Panel>
        <Panel className="p-3">
          <span className="block text-[10px] text-[var(--text-muted)] uppercase">Duplicates Reused</span>
          <span className="font-mono text-base font-semibold tabular-nums">
            {statistics.duplicate_files_reused}
          </span>
        </Panel>
        <Panel className="p-3">
          <span className="block text-[10px] text-[var(--text-muted)] uppercase">Cross-Split Leaks</span>
          <StatusPill tone={statistics.cross_split_duplicate_count > 0 ? "warning" : "success"}>
            {statistics.cross_split_duplicate_count}
          </StatusPill>
        </Panel>
        <Panel className="p-3">
          <span className="block text-[10px] text-[var(--text-muted)] uppercase">Storage</span>
          <span className="font-mono text-sm font-semibold tabular-nums">
            {formatBytes(statistics.total_storage_bytes)}
          </span>
        </Panel>
      </div>

      {/* Attach Existing Library Media Bar */}
      <Panel className="flex flex-wrap items-center justify-between gap-3 p-3.5 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium text-[var(--text-secondary)]">Attach existing media:</span>
          <Select
            aria-label="Select existing media asset"
            value={attachMediaId}
            onChange={(e) => setAttachMediaId(e.target.value)}
            className="max-w-xs text-xs"
          >
            <option value="">Choose library asset...</option>
            {attachableMedia.map((a) => (
              <option key={a.id} value={a.id}>
                {a.original_filename} ({a.media_type})
              </option>
            ))}
          </Select>
          <Select
            aria-label="Target dataset split"
            value={attachSplit}
            onChange={(e) => setAttachSplit(e.target.value as DatasetSplitType)}
            className="text-xs"
          >
            <option value="unspecified">unspecified</option>
            <option value="train">train</option>
            <option value="validation">validation</option>
            <option value="test">test</option>
          </Select>
          <Button
            size="sm"
            variant="secondary"
            disabled={!attachMediaId || attachMutation.isPending}
            onClick={() => attachMutation.mutate()}
          >
            <Plus className="h-3.5 w-3.5" />
            Attach
          </Button>
        </div>

        <Select
          aria-label="Filter members by split"
          value={splitFilter}
          onChange={(e) => setSplitFilter(e.target.value)}
          className="text-xs"
        >
          <option value="">All splits</option>
          <option value="train">train</option>
          <option value="validation">validation</option>
          <option value="test">test</option>
          <option value="unspecified">unspecified</option>
        </Select>
      </Panel>

      {attachMutation.isError ? <ErrorBanner error={attachMutation.error} /> : null}
      {detachMutation.isError ? <ErrorBanner error={detachMutation.error} /> : null}

      {members.length === 0 ? (
        <EmptyState
          icon={Plus}
          title="Dataset has no member assets yet"
          description="Attach existing assets from your Media Library or upload directly into this dataset."
        />
      ) : (
        <Panel className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-sidebar)] text-[11px] text-[var(--text-muted)] uppercase">
              <tr>
                <th className="px-3 py-2.5">Media</th>
                <th className="px-3 py-2.5">Split</th>
                <th className="px-3 py-2.5">Dimensions</th>
                <th className="px-3 py-2.5">Captions</th>
                <th className="px-3 py-2.5 text-right">Membership</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {members.map((item) => (
                <tr key={item.dataset_asset_id} className="hover:bg-[var(--bg-elevated)]/40">
                  <td className="px-3 py-2">
                    <div className="flex items-center gap-2.5">
                      {item.media.thumbnail_url ? (
                        <img
                          src={resolveMediaUrl(item.media.thumbnail_url)}
                          alt={item.media.original_filename}
                          className="h-9 w-12 rounded border border-[var(--border-subtle)] object-cover"
                        />
                      ) : null}
                      <Link
                        href={`/library/${item.media.id}`}
                        className="font-medium text-[var(--text-primary)] hover:text-[var(--accent)]"
                      >
                        {item.media.original_filename}
                      </Link>
                    </div>
                  </td>
                  <td className="px-3 py-2">
                    <StatusPill tone="neutral">{item.split}</StatusPill>
                  </td>
                  <td className="px-3 py-2 font-mono tabular-nums">
                    {item.media.width}×{item.media.height}
                  </td>
                  <td className="px-3 py-2 text-[var(--text-secondary)]">
                    {item.captions.length > 0
                      ? item.captions[0]?.caption
                      : "No caption"}
                  </td>
                  <td className="px-3 py-2 text-right">
                    <Button
                      size="sm"
                      variant="ghost"
                      title="Detach from this dataset without deleting the underlying media file"
                      disabled={detachMutation.isPending}
                      onClick={() => detachMutation.mutate(item.media.id)}
                    >
                      <Link2Off className="h-3.5 w-3.5" />
                      Detach
                    </Button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      )}
    </div>
  );
}

