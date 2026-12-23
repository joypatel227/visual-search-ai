"use client";

import * as React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MotionConfig } from "motion/react";
import { TooltipProvider } from "@/components/ui/primitives";
import { useWorkspaceStore, type RecentSearchEntry } from "@/stores/workspaceStore";

function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: 1,
        staleTime: 10_000,
        refetchOnWindowFocus: false,
      },
      mutations: {
        retry: false,
      },
    },
  });
}

export function Providers({ children }: { children: React.ReactNode }) {
  const [queryClient] = React.useState(createQueryClient);
  const setTheme = useWorkspaceStore((s) => s.setTheme);
  const setDefaultTopK = useWorkspaceStore((s) => s.setDefaultTopK);
  const addRecentSearch = useWorkspaceStore((s) => s.addRecentSearch);

  React.useEffect(() => {
    const savedTheme = window.localStorage.getItem("vsa_theme");
    if (savedTheme === "light" || savedTheme === "dark") {
      setTheme(savedTheme);
    } else {
      document.documentElement.setAttribute("data-theme", "dark");
    }

    const savedTopK = Number(window.localStorage.getItem("vsa_default_top_k"));
    if (Number.isFinite(savedTopK) && savedTopK >= 1 && savedTopK <= 100) {
      setDefaultTopK(savedTopK);
    }

    const rawRecent = window.localStorage.getItem("vsa_recent_searches");
    if (rawRecent) {
      try {
        const parsed = JSON.parse(rawRecent) as RecentSearchEntry[];
        if (Array.isArray(parsed)) {
          for (let i = parsed.length - 1; i >= 0; i -= 1) {
            const item = parsed[i];
            if (item && item.id && item.mode && item.target) {
              addRecentSearch(item);
            }
          }
        }
      } catch {
        window.localStorage.removeItem("vsa_recent_searches");
      }
    }
  }, [setTheme, setDefaultTopK, addRecentSearch]);

  return (
    <QueryClientProvider client={queryClient}>
      <MotionConfig reducedMotion="user">
        <TooltipProvider>{children}</TooltipProvider>
      </MotionConfig>
    </QueryClientProvider>
  );
}

