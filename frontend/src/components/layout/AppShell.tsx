"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  FolderKanban,
  GraduationCap,
  Images,
  Layers,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Settings as SettingsIcon,
  Sun,
  X,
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

const ENGINE_NAV: NavItem[] = [
  { href: "/indexes", label: "Indexes", icon: Layers },
  { href: "/models", label: "AI Models", icon: Cpu },
  { href: "/evaluation", label: "Evaluation", icon: BarChart3 },
  { href: "/training", label: "Training", icon: GraduationCap },
  { href: "/system", label: "System", icon: Database },
  { href: "/settings", label: "Settings", icon: SettingsIcon },
];

const ALL_NAV = [...WORKSPACE_NAV, ...ENGINE_NAV];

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
  const backendOnline = healthQuery.isSuccess && healthQuery.data?.status === "ready";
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
    <div className="space-y-1">
      {!collapsed ? (
        <p className="px-2.5 pt-2 pb-1 text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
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
              "flex items-center gap-2.5 rounded-md px-2.5 py-2 text-[13px] font-medium transition-colors duration-150",
              collapsed ? "justify-center" : "",
              active
                ? "bg-[var(--bg-elevated)] text-[var(--text-primary)] border border-[var(--border-subtle)]"
                : "text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]/60 hover:text-[var(--text-primary)] border border-transparent",
            )}
          >
            <Icon
              className={cn(
                "h-4 w-4 shrink-0",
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
          "hidden md:flex shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-sidebar)] transition-[width] duration-200",
          sidebarCollapsed ? "w-14" : "w-56",
        )}
      >
        <div className="flex h-14 items-center justify-between border-b border-[var(--border-subtle)] px-3">
          <Link
            href="/"
            className="flex items-center gap-2.5 overflow-hidden"
            aria-label="Visual Search AI home"
          >
            <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-[var(--border-strong)] bg-[var(--bg-elevated)]">
              <svg
                width="15"
                height="15"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
              >
                <rect x="2" y="2" width="5" height="5" rx="1" stroke="#A0BBFF" strokeWidth="1.4" />
                <rect x="9" y="2" width="5" height="5" rx="1" stroke="#71717A" strokeWidth="1.2" />
                <rect x="2" y="9" width="5" height="5" rx="1" stroke="#71717A" strokeWidth="1.2" />
                <circle cx="11.5" cy="11.5" r="2.5" stroke="#5BAF89" strokeWidth="1.4" />
              </svg>
            </span>
            {!sidebarCollapsed ? (
              <div className="min-w-0">
                <p className="truncate text-[13px] font-semibold tracking-tight text-[var(--text-primary)]">
                  Visual Search AI
                </p>
                <p className="truncate text-[10px] text-[var(--text-muted)]">
                  Search beyond words.
                </p>
              </div>
            ) : null}
          </Link>
        </div>

        <nav className="flex-1 space-y-4 overflow-y-auto px-2 py-3">
          {renderNavSection("Workspace", WORKSPACE_NAV, sidebarCollapsed)}
          {renderNavSection("Engine & Research", ENGINE_NAV, sidebarCollapsed)}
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
              {renderNavSection("Engine & Research", ENGINE_NAV, false, () => setMobileNavOpen(false))}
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

            <Link
              href="/system"
              title="Inspect local backend connection and system status"
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors",
                backendOnline
                  ? "border-[var(--success)]/30 bg-[var(--success-muted)] text-[var(--success)]"
                  : backendOffline
                    ? "border-[var(--error)]/40 bg-[var(--error-muted)] text-[var(--error)]"
                    : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)]",
              )}
            >
              <span
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  backendOnline
                    ? "bg-[var(--success)]"
                    : backendOffline
                      ? "bg-[var(--error)]"
                      : "bg-[var(--warning)]",
                )}
              />
              <span className="hidden sm:inline">
                {backendOnline
                  ? "Local API ready"
                  : backendOffline
                    ? "Backend offline"
                    : "Connecting..."}
              </span>
            </Link>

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

