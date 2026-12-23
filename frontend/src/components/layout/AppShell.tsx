"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  FolderKanban,
  Images,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Search,
  Sun,
  X,
  ChevronRight,
  Compass,
} from "lucide-react";
import { api } from "@/lib/api/endpoints";
import { cn } from "@/lib/utils";
import { useWorkspaceStore } from "@/stores/workspaceStore";

interface NavItem {
  href: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

const WORKSPACE_NAV: NavItem[] = [
  { href: "/", label: "Search", icon: Search },
  { href: "/library", label: "Media Library", icon: Images },
  { href: "/datasets", label: "Datasets", icon: FolderKanban },
  { href: "/processing", label: "Processing Jobs", icon: Activity },
];

const ALL_NAV = [...WORKSPACE_NAV];

function resolvePageTitle(pathname: string): string {
  if (pathname === "/") return "Search Workspace";
  const matched = ALL_NAV.find(
    (item) => item.href !== "/" && pathname.startsWith(item.href),
  );
  return matched ? matched.label : "Visual Search AI";
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileNavOpen, setMobileNavOpen] = React.useState(false);

  const theme = useWorkspaceStore((s) => s.theme);
  const toggleTheme = useWorkspaceStore((s) => s.toggleTheme);
  const sidebarCollapsed = useWorkspaceStore((s) => s.sidebarCollapsed);
  const toggleSidebar = useWorkspaceStore((s) => s.toggleSidebar);

  const healthQuery = useQuery({
    queryKey: ["health", "ready"],
    queryFn: ({ signal }) => api.getHealthReady(signal),
    refetchInterval: 15_000,
    retry: false,
  });

  const jobsPollQuery = useQuery({
    queryKey: ["jobs", "active-badge"],
    queryFn: () => api.listJobs({ limit: 5, offset: 0 }),
    enabled: healthQuery.isSuccess,
    refetchInterval: (query) => {
      const cnt = query.state.data?.active_job_count ?? 0;
      return cnt > 0 ? 1500 : 12_000;
    },
    retry: false,
  });

  const activeJobCount = jobsPollQuery.data?.active_job_count ?? 0;
  const backendOffline = healthQuery.isError;
  const pageTitle = resolvePageTitle(pathname);

  React.useEffect(() => {
    if (!mobileNavOpen) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") setMobileNavOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mobileNavOpen]);

  const renderNavSection = (
    title: string,
    items: NavItem[],
    collapsed: boolean,
    onNavigate?: () => void,
  ) => (
    <div className="space-y-1.5">
      {!collapsed ? (
        <p className="px-2.5 pt-1 pb-0.5 text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
          {title}
        </p>
      ) : (
        <div className="my-2 border-t border-[var(--border-subtle)]" />
      )}
      {items.map((item) => {
        const active =
          item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
        const Icon = item.icon;
        return (
          <Link
            key={item.href}
            href={item.href}
            onClick={onNavigate}
            title={collapsed ? item.label : undefined}
            aria-current={active ? "page" : undefined}
            className={cn(
              "flex items-center gap-2.5 rounded-xl px-3 py-2.5 text-[13px] font-medium transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)]",
              collapsed ? "justify-center px-2" : "",
              active
                ? "bg-[var(--bg-surface)] text-[var(--text-primary)] border border-[var(--border-subtle)] shadow-[var(--shadow-panel)]"
                : "text-[var(--text-secondary)] hover:bg-[var(--bg-surface)]/80 hover:text-[var(--text-primary)] border border-transparent",
            )}
          >
            <Icon
              className={cn(
                "h-4 w-4 shrink-0 transition-colors",
                active ? "text-[var(--accent)]" : "text-[var(--text-muted)]",
              )}
            />
            {!collapsed ? <span className="truncate">{item.label}</span> : null}
            {!collapsed && item.href === "/processing" && activeJobCount > 0 ? (
              <span className="ml-auto rounded bg-[var(--accent-muted)] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--accent)] tabular-nums">
                {activeJobCount}
              </span>
            ) : null}
          </Link>
        );
      })}
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[var(--bg-app)] text-[var(--text-primary)]">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-[100] focus:rounded-md focus:bg-[var(--accent)] focus:px-3 focus:py-2 focus:text-xs focus:font-semibold focus:text-[var(--accent-fg)]"
      >
        Skip to main content
      </a>

      {/* Desktop Sidebar */}
      <aside
        aria-label="Primary navigation"
        className={cn(
          "hidden md:sticky md:top-0 md:flex md:h-screen shrink-0 flex-col overflow-hidden border-r border-[var(--border-subtle)] bg-[var(--bg-sidebar)]/90 backdrop-blur-md transition-[width] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)]",
          sidebarCollapsed ? "w-16" : "w-64",
        )}
      >
        <div className="p-3 pb-2">
          <div
            className={cn(
              "flex items-center justify-between rounded-xl bg-[var(--ink-pill)] text-[var(--ink-pill-fg)] shadow-sm transition-all",
              sidebarCollapsed ? "justify-center p-2" : "px-3 py-2.5",
            )}
          >
            <Link
              href="/"
              className="flex items-center gap-2.5 overflow-hidden"
              aria-label="Visual Search AI home"
            >
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-white/12">
                <svg
                  width="15"
                  height="15"
                  viewBox="0 0 16 16"
                  fill="none"
                  aria-hidden="true"
                >
                  <rect x="2" y="2" width="5" height="5" rx="1.2" stroke="currentColor" strokeWidth="1.4" />
                  <rect x="9" y="2" width="5" height="5" rx="1.2" stroke="currentColor" strokeOpacity="0.55" strokeWidth="1.2" />
                  <rect x="2" y="9" width="5" height="5" rx="1.2" stroke="currentColor" strokeOpacity="0.55" strokeWidth="1.2" />
                  <circle cx="11.5" cy="11.5" r="2.5" stroke="#5BAF89" strokeWidth="1.5" />
                </svg>
              </span>
              {!sidebarCollapsed ? (
                <span className="truncate text-[13px] font-semibold tracking-tight">
                  Visual Search AI
                </span>
              ) : null}
            </Link>
          </div>

          {!sidebarCollapsed ? (
            <div className="mt-2.5 grid grid-cols-2 gap-2">
              <Link
                href="/datasets"
                className="group flex flex-col justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5 text-xs font-medium text-[var(--text-primary)] transition-all duration-150 hover:-translate-y-0.5 hover:shadow-[var(--shadow-panel)]"
              >
                <Compass className="h-4 w-4 text-[var(--text-secondary)] transition-colors group-hover:text-[var(--accent)]" />
                <div className="mt-2 flex items-center justify-between">
                  <span>Datasets</span>
                  <ChevronRight className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                </div>
              </Link>
              <Link
                href="/library"
                className="group flex flex-col justify-between rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-surface)]/70 p-2.5 text-xs font-medium text-[var(--text-primary)] transition-all duration-150 hover:-translate-y-0.5 hover:border-[var(--accent)] hover:bg-[var(--bg-surface)]"
              >
                <Images className="h-4 w-4 text-[var(--text-secondary)] transition-colors group-hover:text-[var(--accent)]" />
                <div className="mt-2 flex items-center justify-between">
                  <span>Upload</span>
                  <Plus className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                </div>
              </Link>
            </div>
          ) : null}
        </div>

        <nav className="flex-1 space-y-4 overflow-y-auto px-3 py-2">
          {renderNavSection("Workspace", WORKSPACE_NAV, sidebarCollapsed)}
        </nav>

        <div className="border-t border-[var(--border-subtle)] p-2">
          <button
            type="button"
            onClick={toggleSidebar}
            aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="flex w-full items-center justify-center gap-2 rounded-md px-2 py-1.5 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            {sidebarCollapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <>
                <PanelLeftClose className="h-4 w-4" />
                <span>Collapse sidebar</span>
              </>
            )}
          </button>
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileNavOpen ? (
        <div className="fixed inset-0 z-50 flex md:hidden" role="dialog" aria-modal="true" aria-label="Navigation menu">
          <div
            className="fixed inset-0 bg-black/65"
            onClick={() => setMobileNavOpen(false)}
          />
          <aside className="relative z-10 flex w-64 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-sidebar)]">
            <div className="flex h-14 items-center justify-between border-b border-[var(--border-subtle)] px-3">
              <span className="text-sm font-semibold">Visual Search AI</span>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileNavOpen(false)}
                className="rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <nav className="flex-1 space-y-4 overflow-y-auto px-2 py-3">
              {renderNavSection("Workspace", WORKSPACE_NAV, false, () => setMobileNavOpen(false))}
            </nav>
          </aside>
        </div>
      ) : null}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--bg-app)]/95 px-4 backdrop-blur-xs md:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] md:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <h1 className="truncate text-sm font-semibold text-[var(--text-primary)]">
              {pageTitle}
            </h1>
          </div>

          <div className="flex items-center gap-2.5">
            {activeJobCount > 0 ? (
              <Link
                href="/processing"
                className="inline-flex items-center gap-1.5 rounded-md border border-[var(--accent)]/35 bg-[var(--accent-muted)] px-2.5 py-1 text-xs font-medium text-[var(--accent)]"
              >
                <Activity className="h-3.5 w-3.5 animate-pulse" />
                <span className="tabular-nums">{activeJobCount} running</span>
              </Link>
            ) : null}

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              {theme === "dark" ? (
                <Sun className="h-4 w-4" />
              ) : (
                <Moon className="h-4 w-4" />
              )}
            </button>
          </div>
        </header>

        {backendOffline ? (
          <div
            role="status"
            className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--error)]/30 bg-[var(--error-muted)] px-4 py-2 text-xs text-[var(--text-primary)] md:px-6"
          >
            <span>
              Local backend is unreachable at <code className="font-mono">http://127.0.0.1:8000</code>.
              Start FastAPI locally and retry without losing workspace filters.
            </span>
            <button
              type="button"
              onClick={() => healthQuery.refetch()}
              className="rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium hover:bg-[var(--bg-elevated)] cursor-pointer"
            >
              Reconnect
            </button>
          </div>
        ) : null}

        <main id="main-content" className="min-w-0 flex-1 px-4 py-5 md:px-6 md:py-6">
          {children}
        </main>
      </div>
    </div>
  );
}

