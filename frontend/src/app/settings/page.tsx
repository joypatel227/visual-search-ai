"use client";

import * as React from "react";
import { useQueryClient } from "@tanstack/react-query";
import { ShieldCheck } from "lucide-react";
import { getApiBaseUrl, isLocalApiBaseUrl } from "@/lib/api/client";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import {
  Button,
  Input,
  Panel,
  Select,
  StatusPill,
} from "@/components/ui/primitives";

export default function SettingsPage() {
  const queryClient = useQueryClient();
  const theme = useWorkspaceStore((s) => s.theme);
  const setTheme = useWorkspaceStore((s) => s.setTheme);
  const defaultTopK = useWorkspaceStore((s) => s.defaultTopK);
  const setDefaultTopK = useWorkspaceStore((s) => s.setDefaultTopK);
  const resultViewMode = useWorkspaceStore((s) => s.resultViewMode);
  const setResultViewMode = useWorkspaceStore((s) => s.setResultViewMode);
  const clearRecentSearches = useWorkspaceStore((s) => s.clearRecentSearches);

  const savedApiUrl = React.useSyncExternalStore(
    () => () => {},
    () => getApiBaseUrl(),
    () => "http://127.0.0.1:8000",
  );
  const [apiUrlDraft, setApiUrlDraft] = React.useState<string | null>(null);
  const apiUrlInput = apiUrlDraft ?? savedApiUrl;
  const [urlError, setUrlError] = React.useState<string | null>(null);
  const [savedNotice, setSavedNotice] = React.useState<string | null>(null);

  const handleSaveApiUrl = (ev: React.FormEvent) => {
    ev.preventDefault();
    const cleaned = apiUrlInput.trim().replace(/\/+$/, "");
    if (!isLocalApiBaseUrl(cleaned)) {
      setUrlError(
        "Security constraint: Backend URL must remain strictly loopback (http://127.0.0.1 or http://localhost).",
      );
      return;
    }
    setUrlError(null);
    window.localStorage.setItem("vsa_api_base_url", cleaned);
    setApiUrlDraft(cleaned);
    setSavedNotice(`Saved local backend endpoint: ${cleaned}`);
    void queryClient.invalidateQueries();
  };

  return (
    <div className="mx-auto max-w-3xl space-y-5">
      <div>
        <h2 className="text-lg font-semibold text-[var(--text-primary)]">
          Local Application Preferences
        </h2>
        <p className="text-xs text-[var(--text-secondary)]">
          Configure appearance, default retrieval display options, and local backend connection. Preferences persist locally in browser storage without external services.
        </p>
      </div>

      <Panel className="p-4 space-y-4 text-xs">
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">Interface &amp; Defaults</h3>
        <div className="grid gap-4 sm:grid-cols-3">
          <div>
            <label htmlFor="pref-theme" className="mb-1 block text-[var(--text-secondary)]">
              Color Theme
            </label>
            <Select
              id="pref-theme"
              value={theme}
              onChange={(e) => setTheme(e.target.value as "dark" | "light")}
              className="w-full text-xs"
            >
              <option value="dark">Dark (#101114)</option>
              <option value="light">Light (#F7F8FA)</option>
            </Select>
          </div>

          <div>
            <label htmlFor="pref-layout" className="mb-1 block text-[var(--text-secondary)]">
              Default Search View
            </label>
            <Select
              id="pref-layout"
              value={resultViewMode}
              onChange={(e) => setResultViewMode(e.target.value as "grid" | "list")}
              className="w-full text-xs"
            >
              <option value="grid">Media Grid</option>
              <option value="list">Compact List</option>
            </Select>
          </div>

          <div>
            <label htmlFor="pref-topk" className="mb-1 block text-[var(--text-secondary)]">
              Default Top-K Results
            </label>
            <Input
              id="pref-topk"
              type="number"
              min={1}
              max={100}
              value={defaultTopK}
              onChange={(e) => {
                const next = Math.max(1, Math.min(100, Number(e.target.value) || 12));
                window.localStorage.setItem("vsa_default_top_k", String(next));
                setDefaultTopK(next);
              }}
              className="font-mono text-xs tabular-nums"
            />
          </div>
        </div>

        <div className="border-t border-[var(--border-subtle)] pt-3">
          <Button size="sm" variant="secondary" onClick={clearRecentSearches}>
            Clear Local Search History
          </Button>
        </div>
      </Panel>

      <Panel className="p-4 space-y-3 text-xs">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-[var(--text-primary)]">
            Local Backend Connection
          </h3>
          <StatusPill tone="success">
            <ShieldCheck className="h-3 w-3" /> Loopback Enforced
          </StatusPill>
        </div>

        <form onSubmit={handleSaveApiUrl} className="flex flex-wrap items-center gap-2">
          <label htmlFor="api-base-url" className="sr-only">
            Local FastAPI Base URL
          </label>
          <Input
            id="api-base-url"
            value={apiUrlInput}
            onChange={(e) => setApiUrlDraft(e.target.value)}
            className="min-w-[260px] flex-1 font-mono text-xs"
          />
          <Button type="submit" size="md" variant="primary">
            Apply Endpoint
          </Button>
        </form>

        {urlError ? <p className="text-[var(--error)]">{urlError}</p> : null}
        {savedNotice ? <p className="text-[var(--success)]">{savedNotice}</p> : null}

        <p className="text-[11px] leading-5 text-[var(--text-muted)]">
          Security Notice: Visual Search AI runs strictly locally on <code className="font-mono">localhost:3000</code> and <code className="font-mono">127.0.0.1:8000</code> without multi-tenant authentication. Do not expose this application directly to public networks.
        </p>
      </Panel>
    </div>
  );
}

