"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  Cpu,
  FileSpreadsheet,
  Gauge,
  LayoutDashboard,
  Menu,
  Sparkles,
  X,
} from "lucide-react";
import { fetchHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";

const NAV_ITEMS = [
  { href: "/", label: "Home Dashboard", desc: "Fleet & EDA overview", icon: LayoutDashboard },
  { href: "/predict", label: "Single Prediction", desc: "Real-time unit scoring", icon: Activity },
  { href: "/bulk", label: "Bulk CSV Scoring", desc: "Batch diagnostics upload", icon: FileSpreadsheet },
  { href: "/performance", label: "Model Performance", desc: "Metrics, ROC & threshold", icon: Gauge },
  { href: "/explainability", label: "Explainability", desc: "SHAP attributions", icon: Sparkles },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [apiError, setApiError] = useState(false);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((res) => {
        if (active) {
          setHealth(res);
          setApiError(false);
        }
      })
      .catch(() => {
        if (active) setApiError(true);
      });
    return () => {
      active = false;
    };
  }, []);

  const SidebarContent = (
    <div className="flex h-full flex-col bg-[#0a101d] text-slate-200">
      <div className="flex items-center justify-between border-b border-slate-800/90 px-5 py-4">
        <Link href="/" className="flex items-center gap-3" onClick={() => setMobileOpen(false)}>
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-blue-500/40 bg-blue-500/15 text-blue-400">
            <Cpu className="h-5 w-5" />
          </div>
          <div>
            <p className="text-sm font-bold tracking-tight text-white">SentinelAI</p>
            <p className="text-[11px] font-medium uppercase tracking-wider text-blue-400">
              Predictive Ops
            </p>
          </div>
        </Link>
        <button
          type="button"
          className="rounded-md p-1 text-slate-400 hover:bg-slate-800 lg:hidden"
          onClick={() => setMobileOpen(false)}
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-1.5 px-3 py-4">
        <p className="px-3 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
          Analytics Suite
        </p>
        {NAV_ITEMS.map((item) => {
          const isActive = pathname === item.href;
          const Icon = item.icon;
          return (
            <Link
              key={item.href}
              href={item.href}
              onClick={() => setMobileOpen(false)}
              className={`group flex items-center gap-3 rounded-xl px-3 py-2.5 transition ${
                isActive
                  ? "border border-blue-500/35 bg-blue-600/15 text-white shadow-sm"
                  : "border border-transparent text-slate-400 hover:border-slate-800 hover:bg-slate-900/80 hover:text-slate-100"
              }`}
            >
              <Icon
                className={`h-4 w-4 shrink-0 ${
                  isActive ? "text-blue-400" : "text-slate-500 group-hover:text-slate-300"
                }`}
              />
              <div className="min-w-0">
                <p className="truncate text-sm font-medium">{item.label}</p>
                <p className="truncate text-[11px] text-slate-500">{item.desc}</p>
              </div>
            </Link>
          );
        })}
      </nav>

      <div className="border-t border-slate-800/90 p-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Inference Engine
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                health?.model_loaded
                  ? "bg-emerald-500/15 text-emerald-300"
                  : apiError
                  ? "bg-red-500/15 text-red-300"
                  : "bg-slate-800 text-slate-400"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health?.model_loaded ? "bg-emerald-400" : apiError ? "bg-red-400" : "bg-slate-500"
                }`}
              />
              {health?.model_loaded ? "Online" : apiError ? "Offline" : "Checking"}
            </span>
          </div>
          {health ? (
            <div className="mt-2 space-y-1 text-xs text-slate-400">
              <p className="truncate font-medium text-slate-200">{health.selected_model}</p>
              <div className="flex items-center justify-between text-[11px]">
                <span>Threshold: {health.decision_threshold.toFixed(2)}</span>
                <span>{health.dataset_records.toLocaleString()} rows</span>
              </div>
            </div>
          ) : (
            <p className="mt-2 text-xs text-slate-500">
              {apiError ? "Backend API unreachable" : "Connecting to FastAPI..."}
            </p>
          )}
        </div>
        <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
          AI4I 2020 Synthetic Benchmark Prototype. Not certified for safety-critical control.
        </p>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100 lg:flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:block lg:w-72 lg:border-r lg:border-slate-800/90">
        {SidebarContent}
      </aside>

      {/* Mobile Top Bar */}
      <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-800 bg-[#0a101d]/95 px-4 py-3 backdrop-blur lg:hidden">
        <Link href="/" className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-blue-500/40 bg-blue-500/15 text-blue-400">
            <Cpu className="h-4 w-4" />
          </div>
          <span className="text-sm font-bold text-white">SentinelAI Predictive Ops</span>
        </Link>
        <button
          type="button"
          onClick={() => setMobileOpen(true)}
          className="rounded-lg border border-slate-800 bg-slate-900 p-2 text-slate-300 hover:bg-slate-800"
          aria-label="Open navigation"
        >
          <Menu className="h-5 w-5" />
        </button>
      </header>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/70" onClick={() => setMobileOpen(false)} />
          <div className="relative z-10 w-72 max-w-[85vw] border-r border-slate-800 shadow-2xl">
            {SidebarContent}
          </div>
        </div>
      )}

      {/* Main Content */}
      <main className="min-w-0 flex-1 lg:pl-72">
        <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">{children}</div>
      </main>
    </div>
  );
}
