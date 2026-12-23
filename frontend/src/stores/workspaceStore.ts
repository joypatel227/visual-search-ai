"use client";

import { create } from "zustand";
import type { VisualReferenceState } from "@/features/search/compatibility";
import type {
  SearchModeLiteral,
  SearchTargetLiteral,
  SpatialConstraintIn,
} from "@/types/api";

export interface RecentSearchEntry {
  id: string;
  query: string;
  mode: SearchModeLiteral;
  target: SearchTargetLiteral;
  timestampIso: string;
}

export interface SearchComposerState {
  mode: SearchModeLiteral;
  target: SearchTargetLiteral;
  query: string;
  reference: VisualReferenceState | null;
  sourceDescription: string;
  positiveConcepts: string[];
  negativeConcepts: string[];
  excludeClassLabels: string[];
  spatialConstraints: SpatialConstraintIn[];
  requireSpatialSatisfaction: boolean;
  groupByParentImage: boolean;
  datasetId: string;
  profile: string;
  topK: number;
  imageWeight: number;
  textWeight: number;
  negativeWeight: number;
  compositionStrategy: "weighted_embedding" | "score_fusion" | "text_difference";
  videoScoreAggregation: "max_frame" | "top_k_mean" | "segment" | "combined";
  enableDiversity: boolean;
  enableNoMatchThreshold: boolean;
  allowStale: boolean;
  explain: boolean;
}

interface WorkspaceStoreState {
  theme: "dark" | "light";
  sidebarCollapsed: boolean;
  defaultTopK: number;
  resultViewMode: "grid" | "list";
  composer: SearchComposerState;
  recentSearches: RecentSearchEntry[];

  setTheme: (theme: "dark" | "light") => void;
  toggleTheme: () => void;
  setSidebarCollapsed: (collapsed: boolean) => void;
  toggleSidebar: () => void;
  setDefaultTopK: (topK: number) => void;
  setResultViewMode: (view: "grid" | "list") => void;
  updateComposer: (patch: Partial<SearchComposerState>) => void;
  setReference: (next: VisualReferenceState | null) => void;
  clearComposer: () => void;
  addRecentSearch: (entry: RecentSearchEntry) => void;
  clearRecentSearches: () => void;
}

const DEFAULT_COMPOSER: SearchComposerState = {
  mode: "auto",
  target: "image",
  query: "",
  reference: null,
  sourceDescription: "",
  positiveConcepts: [],
  negativeConcepts: [],
  excludeClassLabels: [],
  spatialConstraints: [],
  requireSpatialSatisfaction: false,
  groupByParentImage: false,
  datasetId: "",
  profile: "phase09_validated_hybrid",
  topK: 12,
  imageWeight: 0.5,
  textWeight: 0.5,
  negativeWeight: 0.35,
  compositionStrategy: "weighted_embedding",
  videoScoreAggregation: "max_frame",
  enableDiversity: false,
  enableNoMatchThreshold: false,
  allowStale: false,
  explain: true,
};

function revokeIfNeeded(ref: VisualReferenceState | null) {
  if (ref?.objectUrl && ref.objectUrl.startsWith("blob:")) {
    URL.revokeObjectURL(ref.objectUrl);
  }
}

export const useWorkspaceStore = create<WorkspaceStoreState>((set) => ({
  theme: "dark",
  sidebarCollapsed: false,
  defaultTopK: 12,
  resultViewMode: "grid",
  composer: DEFAULT_COMPOSER,
  recentSearches: [],

  setTheme: (theme) => {
    if (typeof document !== "undefined") {
      document.documentElement.setAttribute("data-theme", theme);
      window.localStorage.setItem("vsa_theme", theme);
    }
    set({ theme });
  },

  toggleTheme: () =>
    set((state) => {
      const next = state.theme === "dark" ? "light" : "dark";
      if (typeof document !== "undefined") {
        document.documentElement.setAttribute("data-theme", next);
        window.localStorage.setItem("vsa_theme", next);
      }
      return { theme: next };
    }),

  setSidebarCollapsed: (sidebarCollapsed) => set({ sidebarCollapsed }),
  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setDefaultTopK: (defaultTopK) =>
    set((s) => ({ defaultTopK, composer: { ...s.composer, topK: defaultTopK } })),
  setResultViewMode: (resultViewMode) => set({ resultViewMode }),

  updateComposer: (patch) =>
    set((s) => ({
      composer: { ...s.composer, ...patch },
    })),

  setReference: (next) =>
    set((s) => {
      if (s.composer.reference && s.composer.reference.objectUrl !== next?.objectUrl) {
        revokeIfNeeded(s.composer.reference);
      }
      return {
        composer: { ...s.composer, reference: next },
      };
    }),

  clearComposer: () =>
    set((s) => {
      revokeIfNeeded(s.composer.reference);
      return {
        composer: { ...DEFAULT_COMPOSER, topK: s.defaultTopK },
      };
    }),

  addRecentSearch: (entry) =>
    set((s) => {
      const deduped = s.recentSearches.filter(
        (x) => !(x.query === entry.query && x.mode === entry.mode && x.target === entry.target),
      );
      const next = [entry, ...deduped].slice(0, 8);
      if (typeof window !== "undefined") {
        window.localStorage.setItem("vsa_recent_searches", JSON.stringify(next));
      }
      return { recentSearches: next };
    }),

  clearRecentSearches: () => {
    if (typeof window !== "undefined") {
      window.localStorage.removeItem("vsa_recent_searches");
    }
    set({ recentSearches: [] });
  },
}));

