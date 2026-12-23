import type {
  SearchCapabilitiesData,
  SearchModeLiteral,
  SearchTargetLiteral,
  SpatialConstraintIn,
} from "@/types/api";

export const FALLBACK_MODE_TARGET_MATRIX: Record<SearchModeLiteral, SearchTargetLiteral[]> = {
  semantic: ["image", "region", "video", "video_frame", "video_segment", "all"],
  lexical: ["image", "video", "all"],
  hybrid: ["image", "region", "video", "video_frame", "video_segment", "all"],
  object: ["image", "region"],
  compositional: ["image", "region", "video", "video_frame", "video_segment", "all"],
  spatial: ["image", "region", "all"],
  video: ["video", "video_frame", "video_segment"],
  auto: ["image", "region", "video", "video_frame", "video_segment", "all"],
};

export interface VisualReferenceState {
  kind: "media" | "region" | "frame" | "upload";
  id?: string;
  label: string;
  thumbnailUrl?: string;
  file?: File;
  objectUrl?: string;
  cropBox?: [number, number, number, number] | null;
}

export function getAllowedTargetsForMode(
  mode: SearchModeLiteral,
  capabilities?: SearchCapabilitiesData | null,
): SearchTargetLiteral[] {
  const fromApi = capabilities?.valid_mode_target_matrix?.[mode];
  if (fromApi && fromApi.length > 0) {
    return fromApi as SearchTargetLiteral[];
  }
  return FALLBACK_MODE_TARGET_MATRIX[mode] ?? ["image"];
}

export function isModeTargetValid(
  mode: SearchModeLiteral,
  target: SearchTargetLiteral,
  capabilities?: SearchCapabilitiesData | null,
): boolean {
  return getAllowedTargetsForMode(mode, capabilities).includes(target);
}

export function validateSearchCombination(params: {
  mode: SearchModeLiteral;
  target: SearchTargetLiteral;
  query: string;
  reference: VisualReferenceState | null;
  positiveConcepts: string[];
  negativeConcepts: string[];
  spatialConstraints: SpatialConstraintIn[];
  capabilities?: SearchCapabilitiesData | null;
}): { valid: boolean; reason: string | null } {
  const {
    mode,
    target,
    query,
    reference,
    positiveConcepts,
    negativeConcepts,
    spatialConstraints,
    capabilities,
  } = params;

  if (!isModeTargetValid(mode, target, capabilities)) {
    return {
      valid: false,
      reason: `Mode '${mode}' does not support target '${target}'.`,
    };
  }

  const trimmedQuery = query.trim();
  const hasAnySignal = Boolean(
    trimmedQuery || reference || positiveConcepts.length > 0 || spatialConstraints.length > 0,
  );
  if (!hasAnySignal) {
    return {
      valid: false,
      reason: "Enter a query, attach a visual reference, add concepts, or add a spatial constraint.",
    };
  }

  if (mode === "lexical") {
    if (!trimmedQuery) {
      return {
        valid: false,
        reason: "Lexical mode requires a keyword or filename query.",
      };
    }
    if (reference) {
      return {
        valid: false,
        reason: "Lexical mode operates purely on indexed text metadata and cannot take a visual reference.",
      };
    }
  }

  if (mode === "object" && reference?.kind === "frame") {
    return {
      valid: false,
      reason: "Object search does not accept video frame references; select Video mode or an image/region.",
    };
  }

  if (mode === "spatial" && !trimmedQuery && spatialConstraints.length === 0) {
    return {
      valid: false,
      reason: "Spatial search requires structured spatial constraints or a descriptive spatial query.",
    };
  }

  if (mode === "compositional" && negativeConcepts.length > 0 && !reference && !trimmedQuery && positiveConcepts.length === 0) {
    return {
      valid: false,
      reason: "Provide a query, visual reference, or positive concept alongside negative concepts.",
    };
  }

  return { valid: true, reason: null };
}

export const SEARCH_MODE_DESCRIPTIONS: Record<
  SearchModeLiteral,
  { label: string; summary: string; detail: string }
> = {
  auto: {
    label: "Auto",
    summary: "Deterministic routing from query and inputs",
    detail: "Selects video, spatial, compositional, object, hybrid, or semantic search automatically.",
  },
  semantic: {
    label: "Semantic",
    summary: "CLIP ViT-B/32 visual concept similarity",
    detail: "Matches images, regions, or frames in normalized 512-dim CLIP embedding space.",
  },
  lexical: {
    label: "Lexical",
    summary: "SQLite FTS5 BM25 keyword matching",
    detail: "Exact filenames, captions, dataset names, and metadata tokens without neural scoring.",
  },
  hybrid: {
    label: "Hybrid",
    summary: "Dense CLIP + sparse BM25 fusion & re-ranking",
    detail: "Combines semantic and lexical signals using the validated Phase 09 weighted-RRF preset.",
  },
  object: {
    label: "Object",
    summary: "RT-DETR R18vd detected region search",
    detail: "Retrieves individual detected bounding boxes and optionally groups hits by source image.",
  },
  compositional: {
    label: "Compositional",
    summary: "Reference image + text or positive/negative concepts",
    detail: "Blends image and text embeddings or applies soft positive/negative semantic preferences.",
  },
  spatial: {
    label: "Spatial",
    summary: "Explicit 2D bounding-box relation constraints",
    detail: "Evaluates 2D geometric predicates (left_of, right_of, above, below, near, overlapping, inside).",
  },
  video: {
    label: "Video",
    summary: "Sampled frame and temporal segment retrieval",
    detail: "Matches uniformly sampled video frames and mean-pooled windows with timestamp playback links.",
  },
};

