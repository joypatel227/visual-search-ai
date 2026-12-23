"use client";

import * as React from "react";
import { motion } from "motion/react";
import {
  ImagePlus,
  Layers,
  Link2,
  Plus,
  RotateCcw,
  Search as SearchIcon,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload,
  UploadCloud,
  X,
} from "lucide-react";
import {
  FALLBACK_MODE_TARGET_MATRIX,
  SEARCH_MODE_DESCRIPTIONS,
  getAllowedTargetsForMode,
  validateSearchCombination,
} from "@/features/search/compatibility";
import { cn } from "@/lib/utils";
import { validateLocalMediaFile } from "@/lib/validation/schemas";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import { Button, Input, Select, StatusPill, Switch } from "@/components/ui/primitives";
import { HeroVisualOrb, ModeGraphic } from "./BrandVisuals";
import type {
  DatasetOut,
  SearchCapabilitiesData,
  SearchModeLiteral,
  SearchTargetLiteral,
  SpatialRelationshipLiteral,
  UnifiedProfilesData,
} from "@/types/api";

const ALL_MODES: SearchModeLiteral[] = [
  "auto",
  "semantic",
  "lexical",
  "hybrid",
  "object",
  "compositional",
  "spatial",
  "video",
];

const TARGET_LABELS: Record<SearchTargetLiteral, string> = {
  image: "Images",
  region: "Object Regions",
  video: "Videos (Grouped)",
  video_frame: "Video Frames",
  video_segment: "Video Segments",
  all: "All Domains",
};

const SPATIAL_RELATIONSHIPS: Array<{ value: SpatialRelationshipLiteral; label: string }> = [
  { value: "left_of", label: "Left of" },
  { value: "right_of", label: "Right of" },
  { value: "above", label: "Above" },
  { value: "below", label: "Below" },
  { value: "near", label: "Near" },
  { value: "overlapping", label: "Overlapping" },
  { value: "inside", label: "Inside" },
];

const EXAMPLE_QUERIES: Array<{
  label: string;
  query: string;
  mode: SearchModeLiteral;
  target: SearchTargetLiteral;
}> = [
  { label: "Semantic scene", query: "team collaborating around screens", mode: "auto", target: "image" },
  { label: "Exact filename / tag", query: "dashboard", mode: "lexical", target: "image" },
  { label: "Detected object", query: "person wearing jacket", mode: "object", target: "region" },
  { label: "Video moment", query: "red frame transition", mode: "video", target: "video_segment" },
];

export function SearchComposer({
  capabilities,
  profiles,
  datasets,
  isSearching,
  compactHero = false,
  onSubmitSearch,
  onCancelSearch,
}: {
  capabilities?: SearchCapabilitiesData | null;
  profiles?: UnifiedProfilesData | null;
  datasets: DatasetOut[];
  isSearching: boolean;
  compactHero?: boolean;
  onSubmitSearch: () => void;
  onCancelSearch?: () => void;
}) {
  const composer = useWorkspaceStore((s) => s.composer);
  const recentSearches = useWorkspaceStore((s) => s.recentSearches);
  const updateComposer = useWorkspaceStore((s) => s.updateComposer);
  const setReference = useWorkspaceStore((s) => s.setReference);
  const clearComposer = useWorkspaceStore((s) => s.clearComposer);
  const clearRecentSearches = useWorkspaceStore((s) => s.clearRecentSearches);

  const [showAdvanced, setShowAdvanced] = React.useState(false);
  const [showRefPicker, setShowRefPicker] = React.useState(false);
  const [refUrlDraft, setRefUrlDraft] = React.useState("");
  const [loadingUrl, setLoadingUrl] = React.useState(false);
  const [dragActive, setDragActive] = React.useState(false);
  const [uploadError, setUploadError] = React.useState<string | null>(null);
  const [posDraft, setPosDraft] = React.useState("");
  const [negDraft, setNegDraft] = React.useState("");
  const [exclDraft, setExclDraft] = React.useState("");
  const [spSubject, setSpSubject] = React.useState("");
  const [spRel, setSpRel] = React.useState<SpatialRelationshipLiteral>("left_of");
  const [spObject, setSpObject] = React.useState("");
  const [cropInputs, setCropInputs] = React.useState({ x1: "", y1: "", x2: "", y2: "" });
  const [useCrop, setUseCrop] = React.useState(false);
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);

  const validation = validateSearchCombination({
    mode: composer.mode,
    target: composer.target,
    query: composer.query,
    reference: composer.reference,
    positiveConcepts: composer.positiveConcepts,
    negativeConcepts: composer.negativeConcepts,
    spatialConstraints: composer.spatialConstraints,
    capabilities,
  });

  const handleModeChange = (nextMode: SearchModeLiteral) => {
    const validTargets = getAllowedTargetsForMode(nextMode, capabilities);
    const nextTarget = validTargets.includes(composer.target)
      ? composer.target
      : (validTargets[0] ?? "image");
    updateComposer({ mode: nextMode, target: nextTarget });
  };

  const attachLocalFile = (file: File) => {
    const checked = validateLocalMediaFile(file);
    if (!checked.ok || checked.kind !== "image") {
      setUploadError(
        checked.error || "Query reference uploads support JPEG, PNG, or WebP images.",
      );
      return;
    }
    setUploadError(null);
    setShowRefPicker(false);
    const objUrl = URL.createObjectURL(file);
    setReference({
      kind: "upload",
      label: file.name,
      file,
      objectUrl: objUrl,
      thumbnailUrl: objUrl,
      cropBox: null,
    });
    if (composer.mode === "lexical") {
      updateComposer({ mode: "auto" });
    }
  };

  const attachImageFromUrl = async (rawUrl: string) => {
    const trimmed = rawUrl.trim();
    if (!trimmed) {
      setUploadError("Paste an image URL (http://, https://, or data:image/...).");
      return;
    }
    if (
      !trimmed.startsWith("http://") &&
      !trimmed.startsWith("https://") &&
      !trimmed.startsWith("data:image/")
    ) {
      setUploadError("URL must start with http://, https://, or data:image/.");
      return;
    }

    setLoadingUrl(true);
    setUploadError(null);
    try {
      const res = await fetch(trimmed);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const mime = blob.type.toLowerCase();
      const extMap: Record<string, string> = {
        "image/jpeg": "jpg",
        "image/jpg": "jpg",
        "image/png": "png",
        "image/webp": "webp",
      };
      const mappedExt = extMap[mime];
      if (!mappedExt) {
        setUploadError(
          `URL returned unsupported type '${mime || "unknown"}'. Use a JPEG, PNG, or WebP image.`,
        );
        return;
      }
      let baseName = `url-reference.${mappedExt}`;
      try {
        const parsed = new URL(trimmed);
        const lastSeg = parsed.pathname.split("/").pop();
        if (lastSeg && /\.(jpe?g|png|webp)$/i.test(lastSeg)) {
          baseName = lastSeg;
        }
      } catch {
        // data URL or opaque path fallback
      }
      const file = new File([blob], baseName, {
        type: mime === "image/jpg" ? "image/jpeg" : mime,
      });
      setRefUrlDraft("");
      attachLocalFile(file);
    } catch {
      setUploadError(
        "Could not load image from this URL (CORS blocked by remote host or unreachable). Download or drag & drop the file instead.",
      );
    } finally {
      setLoadingUrl(false);
    }
  };

  const handleApplyCrop = (enabled: boolean) => {
    setUseCrop(enabled);
    if (!composer.reference || composer.reference.kind !== "upload") return;
    if (!enabled) {
      setReference({ ...composer.reference, cropBox: null });
      return;
    }
    const nums = [cropInputs.x1, cropInputs.y1, cropInputs.x2, cropInputs.y2].map(Number);
    if (nums.every((n) => Number.isFinite(n) && n >= 0) && nums[2]! > nums[0]! && nums[3]! > nums[1]!) {
      setReference({
        ...composer.reference,
        cropBox: [nums[0]!, nums[1]!, nums[2]!, nums[3]!],
      });
    }
  };

  const handleAddChip = (
    draft: string,
    list: string[],
    field: "positiveConcepts" | "negativeConcepts" | "excludeClassLabels",
    clearFn: () => void,
  ) => {
    const cleaned = draft.trim();
    if (!cleaned || list.includes(cleaned)) return;
    updateComposer({ [field]: [...list, cleaned] });
    clearFn();
  };

  const handleAddSpatial = () => {
    if (!spSubject.trim() || !spObject.trim()) return;
    updateComposer({
      mode: composer.mode === "auto" ? "spatial" : composer.mode,
      spatialConstraints: [
        ...composer.spatialConstraints,
        {
          subject: spSubject.trim(),
          relationship: spRel,
          object: spObject.trim(),
        },
      ],
    });
    setSpSubject("");
    setSpObject("");
  };

  const modeSupportedTargets =
    capabilities?.valid_mode_target_matrix?.[composer.mode] ??
    FALLBACK_MODE_TARGET_MATRIX[composer.mode];

  return (
    <div className="mx-auto w-full max-w-[980px] space-y-5">
      {/* Editorial Hero */}
      {!compactHero ? (
        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
          className="pt-2 text-center"
        >
          <HeroVisualOrb />
          <h2 className="mt-3 text-2xl font-semibold tracking-[-0.03em] text-[var(--text-primary)] sm:text-[28px]">
            Search beyond words.
          </h2>
          <p className="mx-auto mt-1 max-w-xl text-xs text-[var(--text-secondary)] sm:text-sm">
            Find images, detected objects, spatial layouts, and video moments — locally.
          </p>
        </motion.div>
      ) : null}

      {/* Visual Mode Tiles */}
      <div className="space-y-2">
        <div
          role="tablist"
          aria-label="Search mode"
          className="grid grid-cols-4 gap-2 sm:grid-cols-8"
        >
          {ALL_MODES.map((m) => {
            const active = composer.mode === m;
            const desc = SEARCH_MODE_DESCRIPTIONS[m];
            return (
              <motion.button
                key={m}
                type="button"
                role="tab"
                aria-label={desc.label}
                aria-selected={active}
                title={desc.detail}
                whileHover={{ y: -2 }}
                whileTap={{ scale: 0.97 }}
                transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
                onClick={() => handleModeChange(m)}
                style={active ? { background: "var(--tile-active-bg)" } : undefined}
                className={cn(
                  "group flex flex-col items-center justify-center gap-1.5 rounded-2xl border px-2 py-2.5 text-center transition-all duration-200 cursor-pointer",
                  active
                    ? "border-[var(--accent)]/50 text-[var(--text-primary)] shadow-[var(--shadow-panel)]"
                    : "border-[var(--border-subtle)] bg-[var(--bg-surface)]/90 text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)]",
                )}
              >
                <ModeGraphic mode={m} active={active} />
                <span
                  aria-hidden="true"
                  className={cn(
                    "text-[11px] font-medium tracking-tight",
                    active ? "font-semibold text-[var(--text-primary)]" : "",
                  )}
                >
                  {desc.label}
                </span>
              </motion.button>
            );
          })}
        </div>
        <p className="text-center text-[11px] text-[var(--text-muted)]">
          {SEARCH_MODE_DESCRIPTIONS[composer.mode].summary}
        </p>
      </div>

      {/* Floating Command Composer Card */}
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5 shadow-[var(--shadow-floating)] md:p-4">
        {/* Main Search Form + Visual Dropzone */}
        <form
          onSubmit={(ev) => {
            ev.preventDefault();
            if (validation.valid && !isSearching) onSubmitSearch();
          }}
          onDragOver={(ev) => {
            ev.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(ev) => {
            ev.preventDefault();
            setDragActive(false);
            const dropped = ev.dataTransfer.files?.[0];
            if (dropped) {
              attachLocalFile(dropped);
              return;
            }
            const uri =
              ev.dataTransfer.getData("text/uri-list") ||
              ev.dataTransfer.getData("text/plain");
            if (uri && (uri.startsWith("http://") || uri.startsWith("https://") || uri.startsWith("data:image/"))) {
              void attachImageFromUrl(uri);
            }
          }}
          className={cn(
            "space-y-3 rounded-xl border p-2.5 transition-colors",
            dragActive
              ? "border-[var(--accent)] bg-[var(--accent-muted)]/40"
              : "border-transparent bg-transparent",
          )}
        >
        <div className="flex flex-col gap-2.5 lg:flex-row">
          <div className="relative flex-1">
            <label htmlFor="unified-search-input" className="sr-only">
              Natural language search query
            </label>
            <SearchIcon className="pointer-events-none absolute top-3 left-3 h-4 w-4 text-[var(--text-muted)]" />
            <Input
              id="unified-search-input"
              value={composer.query}
              onChange={(e) => updateComposer({ query: e.target.value })}
              placeholder={
                composer.reference
                  ? "Add modification instruction or leave blank for pure visual similarity..."
                  : composer.mode === "lexical"
                    ? "Enter filename, caption keyword, or dataset tag..."
                    : "Describe scene, object attributes, spatial layout, or video moment..."
              }
              className="h-10 pl-9 pr-9 text-sm"
            />
            {composer.query ? (
              <button
                type="button"
                aria-label="Clear query text"
                onClick={() => updateComposer({ query: "" })}
                className="absolute top-2.5 right-2.5 rounded p-0.5 text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div>
              <label htmlFor="search-target-select" className="sr-only">
                Search target
              </label>
              <Select
                id="search-target-select"
                value={composer.target}
                onChange={(e) =>
                  updateComposer({ target: e.target.value as SearchTargetLiteral })
                }
                className="h-10"
              >
                {(Object.keys(TARGET_LABELS) as SearchTargetLiteral[]).map((t) => {
                  const ok = modeSupportedTargets.includes(t);
                  const vecCount = capabilities?.indexed_vectors_by_domain?.[t];
                  const suffix = vecCount != null ? ` (${vecCount})` : "";
                  return (
                    <option key={t} value={t} disabled={!ok}>
                      {TARGET_LABELS[t]}
                      {suffix}
                      {!ok ? " — unsupported in mode" : ""}
                    </option>
                  );
                })}
              </Select>
            </div>

            <div>
              <label htmlFor="search-dataset-select" className="sr-only">
                Dataset scope
              </label>
              <Select
                id="search-dataset-select"
                value={composer.datasetId}
                onChange={(e) => updateComposer({ datasetId: e.target.value })}
                className="h-10 max-w-[170px]"
              >
                <option value="">All datasets</option>
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.name} ({ds.asset_count})
                  </option>
                ))}
              </Select>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp"
              className="hidden"
              onChange={(e) => {
                const picked = e.target.files?.[0];
                if (picked) attachLocalFile(picked);
                e.currentTarget.value = "";
              }}
            />
            <Button
              variant={showRefPicker ? "primary" : "secondary"}
              size="lg"
              aria-expanded={showRefPicker}
              onClick={() => setShowRefPicker((v) => !v)}
              disabled={composer.mode === "lexical"}
              title={
                composer.mode === "lexical"
                  ? "Lexical mode searches text metadata only"
                  : "Upload, drag & drop, or paste an image URL as visual reference"
              }
            >
              <ImagePlus className="h-4 w-4" />
              <span className="hidden sm:inline">Ref Image</span>
            </Button>

            <Button
              variant="secondary"
              size="lg"
              onClick={() => setShowAdvanced((v) => !v)}
              aria-expanded={showAdvanced}
            >
              <SlidersHorizontal className="h-4 w-4" />
              <span className="hidden sm:inline">Options</span>
            </Button>

            {isSearching && onCancelSearch ? (
              <Button variant="danger" size="lg" onClick={onCancelSearch} className="rounded-xl">
                Stop
              </Button>
            ) : (
              <Button
                type="submit"
                size="lg"
                disabled={!validation.valid || isSearching}
                className="rounded-xl bg-[var(--ink-pill)] text-[var(--ink-pill-fg)] hover:opacity-90"
              >
                <SearchIcon className="h-4 w-4" />
                Search
              </Button>
            )}
          </div>
        </div>

        {dragActive ? (
          <div className="flex items-center justify-center gap-2 rounded-md border border-dashed border-[var(--accent)] bg-[var(--accent-muted)]/30 py-3 text-xs font-medium text-[var(--accent)]">
            <UploadCloud className="h-4 w-4" />
            Drop JPEG, PNG, WebP file or image URL to attach as visual reference
          </div>
        ) : null}

        {showRefPicker && !composer.reference ? (
          <div className="space-y-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-medium text-[var(--text-primary)]">
                Attach Visual Reference (File Drop or Image URL)
              </span>
              <button
                type="button"
                aria-label="Close reference image picker"
                onClick={() => setShowRefPicker(false)}
                className="rounded p-0.5 text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="grid gap-3 md:grid-cols-2">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex flex-col items-center justify-center gap-1.5 rounded-md border border-dashed border-[var(--border-strong)] bg-[var(--bg-app)] px-3 py-4 text-center transition-colors hover:border-[var(--accent)] cursor-pointer"
              >
                <UploadCloud className="h-5 w-5 text-[var(--accent)]" />
                <span className="font-medium text-[var(--text-primary)]">
                  Drag &amp; drop image here or click to browse
                </span>
                <span className="text-[11px] text-[var(--text-muted)]">
                  JPEG, PNG, WebP up to 25 MB (temporary query only)
                </span>
              </button>

              <div className="flex flex-col justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-app)] p-3">
                <label
                  htmlFor="ref-image-url-input"
                  className="flex items-center gap-1.5 font-medium text-[var(--text-primary)]"
                >
                  <Link2 className="h-3.5 w-3.5 text-[var(--accent)]" />
                  Load from Image URL
                </label>
                <div className="flex gap-2">
                  <Input
                    id="ref-image-url-input"
                    value={refUrlDraft}
                    onChange={(e) => setRefUrlDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        void attachImageFromUrl(refUrlDraft);
                      }
                    }}
                    placeholder="https://... or http://127.0.0.1:8000/..."
                    className="h-8 text-xs"
                  />
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={loadingUrl || !refUrlDraft.trim()}
                    onClick={() => void attachImageFromUrl(refUrlDraft)}
                  >
                    {loadingUrl ? "Loading..." : "Load URL"}
                  </Button>
                </div>
                <span className="text-[11px] text-[var(--text-muted)]">
                  Fetched locally in your browser; remote hosts must allow CORS.
                </span>
              </div>
            </div>
          </div>
        ) : null}

        {/* Attached Visual Reference Preview */}
        {composer.reference ? (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5">
            <div className="flex items-center gap-3">
              {composer.reference.thumbnailUrl ? (
                <img
                  src={composer.reference.thumbnailUrl}
                  alt={`Visual reference ${composer.reference.label}`}
                  className="h-12 w-12 rounded border border-[var(--border-subtle)] object-cover"
                />
              ) : (
                <div className="flex h-12 w-12 items-center justify-center rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]">
                  <Upload className="h-4 w-4 text-[var(--text-muted)]" />
                </div>
              )}
              <div>
                <div className="flex items-center gap-2">
                  <StatusPill tone="accent">{composer.reference.kind}</StatusPill>
                  <span className="text-xs font-medium text-[var(--text-primary)]">
                    {composer.reference.label}
                  </span>
                </div>
                <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                  {composer.reference.kind === "upload"
                    ? "Temporary query upload only — never added to your permanent media library."
                    : "Matched against existing indexed asset vectors."}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {composer.reference.kind === "upload" ? (
                <div className="flex items-center gap-2 text-xs">
                  <Switch
                    id="toggle-crop-box"
                    checked={useCrop}
                    onCheckedChange={handleApplyCrop}
                    label="Crop query box"
                  />
                  <label htmlFor="toggle-crop-box" className="text-xs text-[var(--text-secondary)]">
                    Crop box
                  </label>
                  {useCrop ? (
                    <div className="flex items-center gap-1">
                      {(["x1", "y1", "x2", "y2"] as const).map((k) => (
                        <Input
                          key={k}
                          aria-label={`Crop ${k}`}
                          placeholder={k}
                          value={cropInputs[k]}
                          onChange={(e) => {
                            const next = { ...cropInputs, [k]: e.target.value };
                            setCropInputs(next);
                            const nums = [next.x1, next.y1, next.x2, next.y2].map(Number);
                            if (
                              composer.reference &&
                              nums.every((n) => Number.isFinite(n) && n >= 0) &&
                              nums[2]! > nums[0]! &&
                              nums[3]! > nums[1]!
                            ) {
                              setReference({
                                ...composer.reference,
                                cropBox: [nums[0]!, nums[1]!, nums[2]!, nums[3]!],
                              });
                            }
                          }}
                          className="h-7 w-14 px-1.5 font-mono text-xs"
                        />
                      ))}
                    </div>
                  ) : null}
                </div>
              ) : null}

              <Button
                size="sm"
                variant="ghost"
                onClick={() => fileInputRef.current?.click()}
              >
                Replace
              </Button>
              <Button
                size="sm"
                variant="ghost"
                onClick={() => {
                  setUseCrop(false);
                  setReference(null);
                }}
              >
                <Trash2 className="h-3.5 w-3.5" />
                Remove
              </Button>
            </div>
          </div>
        ) : null}

        {uploadError ? (
          <p className="text-xs text-[var(--error)]" role="alert">
            {uploadError}
          </p>
        ) : null}

        {/* Compositional Controls */}
        {(composer.mode === "compositional" || composer.reference !== null || showAdvanced) ? (
          <div className="grid gap-3 border-t border-[var(--border-subtle)] pt-3 md:grid-cols-2">
            <div className="space-y-1.5">
              <label className="text-[11px] font-medium text-[var(--text-secondary)]">
                Positive Semantic Concepts
              </label>
              <div className="flex gap-1.5">
                <Input
                  value={posDraft}
                  onChange={(e) => setPosDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      handleAddChip(posDraft, composer.positiveConcepts, "positiveConcepts", () =>
                        setPosDraft(""),
                      );
                    }
                  }}
                  placeholder="e.g. darker desk, minimalist"
                  className="h-8 text-xs"
                />
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() =>
                    handleAddChip(posDraft, composer.positiveConcepts, "positiveConcepts", () =>
                      setPosDraft(""),
                    )
                  }
                >
                  <Plus className="h-3.5 w-3.5" />
                </Button>
              </div>
              {composer.positiveConcepts.length > 0 ? (
                <div className="flex flex-wrap gap-1 pt-1">
                  {composer.positiveConcepts.map((c) => (
                    <StatusPill key={c} tone="success">
                      +{c}
                      <button
                        type="button"
                        aria-label={`Remove positive concept ${c}`}
                        onClick={() =>
                          updateComposer({
                            positiveConcepts: composer.positiveConcepts.filter((x) => x !== c),
                          })
                        }
                        className="ml-0.5 cursor-pointer"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    </StatusPill>
                  ))}
                </div>
              ) : null}
            </div>

            <div className="space-y-1.5">
              <label className="text-[11px] font-medium text-[var(--text-secondary)]">
                Negative Semantic Preferences (soft penalty, not guaranteed removal)
              </label>
              <div className="flex gap-1.5">
                <Input
                  value={negDraft}
                  onChange={(e) => setNegDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      handleAddChip(negDraft, composer.negativeConcepts, "negativeConcepts", () =>
                        setNegDraft(""),
                      );
                    }
                  }}
                  placeholder="e.g. people, outdoor foliage"
                  className="h-8 text-xs"
                />
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() =>
                    handleAddChip(negDraft, composer.negativeConcepts, "negativeConcepts", () =>
                      setNegDraft(""),
                    )
                  }
                >
                  <Plus className="h-3.5 w-3.5" />
                </Button>
              </div>
              {composer.negativeConcepts.length > 0 ? (
                <div className="flex flex-wrap gap-1 pt-1">
                  {composer.negativeConcepts.map((c) => (
                    <StatusPill key={c} tone="warning">
                      -{c}
                      <button
                        type="button"
                        aria-label={`Remove negative concept ${c}`}
                        onClick={() =>
                          updateComposer({
                            negativeConcepts: composer.negativeConcepts.filter((x) => x !== c),
                          })
                        }
                        className="ml-0.5 cursor-pointer"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    </StatusPill>
                  ))}
                </div>
              ) : null}
            </div>
          </div>
        ) : null}

        {/* Spatial 2D Relation Builder */}
        {(composer.mode === "spatial" || composer.spatialConstraints.length > 0 || showAdvanced) ? (
          <div className="space-y-2 border-t border-[var(--border-subtle)] pt-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] font-medium text-[var(--text-secondary)]">
                2D Spatial Constraints (evaluated strictly in 2D image coordinates — not 3D depth)
              </span>
              <label className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
                <Switch
                  checked={composer.requireSpatialSatisfaction}
                  onCheckedChange={(checked) =>
                    updateComposer({ requireSpatialSatisfaction: checked })
                  }
                  label="Require exact spatial match"
                />
                Strict geometry match
              </label>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Input
                aria-label="Spatial subject concept"
                value={spSubject}
                onChange={(e) => setSpSubject(e.target.value)}
                placeholder="Subject (e.g. mouse)"
                className="h-8 w-40 text-xs"
              />
              <Select
                aria-label="Spatial relationship predicate"
                value={spRel}
                onChange={(e) =>
                  setSpRel(e.target.value as SpatialRelationshipLiteral)
                }
                className="h-8 text-xs"
              >
                {SPATIAL_RELATIONSHIPS.map((rel) => (
                  <option key={rel.value} value={rel.value}>
                    {rel.label}
                  </option>
                ))}
              </Select>
              <Input
                aria-label="Spatial object concept"
                value={spObject}
                onChange={(e) => setSpObject(e.target.value)}
                placeholder="Object (e.g. keyboard)"
                className="h-8 w-40 text-xs"
              />
              <Button size="sm" variant="secondary" onClick={handleAddSpatial}>
                <Plus className="h-3.5 w-3.5" />
                Add relation
              </Button>
            </div>
            {composer.spatialConstraints.length > 0 ? (
              <div className="flex flex-wrap gap-1.5">
                {composer.spatialConstraints.map((c, idx) => (
                  <StatusPill key={`${c.subject}-${c.relationship}-${idx}`} tone="accent">
                    {c.subject} {c.relationship.replaceAll("_", " ")} {c.object}
                    <button
                      type="button"
                      aria-label="Remove spatial constraint"
                      onClick={() =>
                        updateComposer({
                          spatialConstraints: composer.spatialConstraints.filter(
                            (_, i) => i !== idx,
                          ),
                        })
                      }
                      className="ml-0.5 cursor-pointer"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </StatusPill>
                ))}
              </div>
            ) : null}
          </div>
        ) : null}

        {/* Advanced Parameters Panel */}
        {showAdvanced ? (
          <div className="grid gap-3 border-t border-[var(--border-subtle)] pt-3 sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <label className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                Hybrid Profile
              </label>
              <Select
                value={composer.profile}
                onChange={(e) => updateComposer({ profile: e.target.value })}
                className="h-8 w-full text-xs"
              >
                {(profiles?.profiles ?? []).map((p) => (
                  <option key={p.name} value={p.name}>
                    {p.name} {p.status === "validated_default" ? "(Validated default)" : ""}
                  </option>
                ))}
              </Select>
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                Top-K Results ({composer.topK})
              </label>
              <Input
                type="number"
                min={1}
                max={100}
                value={composer.topK}
                onChange={(e) =>
                  updateComposer({
                    topK: Math.max(1, Math.min(100, Number(e.target.value) || 10)),
                  })
                }
                className="h-8 text-xs tabular-nums"
              />
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                Exclude Detected Class
              </label>
              <div className="flex gap-1">
                <Input
                  value={exclDraft}
                  onChange={(e) => setExclDraft(e.target.value)}
                  placeholder="e.g. person"
                  className="h-8 text-xs"
                />
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() =>
                    handleAddChip(exclDraft, composer.excludeClassLabels, "excludeClassLabels", () =>
                      setExclDraft(""),
                    )
                  }
                >
                  Add
                </Button>
              </div>
              {composer.excludeClassLabels.length > 0 ? (
                <div className="mt-1 flex flex-wrap gap-1">
                  {composer.excludeClassLabels.map((lbl) => (
                    <StatusPill key={lbl} tone="error">
                      no:{lbl}
                      <button
                        type="button"
                        onClick={() =>
                          updateComposer({
                            excludeClassLabels: composer.excludeClassLabels.filter(
                              (x) => x !== lbl,
                            ),
                          })
                        }
                      >
                        <X className="h-3 w-3" />
                      </button>
                    </StatusPill>
                  ))}
                </div>
              ) : null}
            </div>

            <div className="space-y-1.5 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-secondary)]">Group objects by image</span>
                <Switch
                  checked={composer.groupByParentImage}
                  onCheckedChange={(v) => updateComposer({ groupByParentImage: v })}
                />
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-secondary)]">MMR diversity</span>
                <Switch
                  checked={composer.enableDiversity}
                  onCheckedChange={(v) => updateComposer({ enableDiversity: v })}
                />
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-secondary)]">Allow stale indexes</span>
                <Switch
                  checked={composer.allowStale}
                  onCheckedChange={(v) => updateComposer({ allowStale: v })}
                />
              </div>
            </div>
          </div>
        ) : null}

        {!validation.valid && (composer.query || composer.reference || composer.spatialConstraints.length > 0) ? (
          <p role="alert" className="text-xs text-[var(--warning)]">
            {validation.reason}
          </p>
        ) : null}
      </form>

      {/* Examples, Recent Queries & Clear Bar */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1 text-[var(--text-muted)]">
            <Sparkles className="h-3 w-3" />
            Try:
          </span>
          {EXAMPLE_QUERIES.map((ex) => (
            <button
              key={ex.label}
              type="button"
              onClick={() =>
                updateComposer({
                  query: ex.query,
                  mode: ex.mode,
                  target: ex.target,
                })
              }
              className="rounded border border-[var(--border-subtle)] bg-[var(--bg-app)] px-2 py-0.5 text-[11px] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              {ex.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {recentSearches.slice(0, 3).map((rec) => (
            <button
              key={rec.id}
              type="button"
              onClick={() =>
                updateComposer({
                  query: rec.query,
                  mode: rec.mode,
                  target: rec.target,
                })
              }
              className="inline-flex items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 px-2 py-0.5 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              <Layers className="h-3 w-3 text-[var(--text-muted)]" />
              <span className="max-w-[140px] truncate">{rec.query || rec.mode}</span>
            </button>
          ))}
          {recentSearches.length > 0 ? (
            <button
              type="button"
              onClick={clearRecentSearches}
              className="text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              Clear history
            </button>
          ) : null}
          <Button size="sm" variant="ghost" onClick={clearComposer}>
            <RotateCcw className="h-3 w-3" />
            Reset
          </Button>
        </div>
      </div>
      </div>
    </div>
  );
}

