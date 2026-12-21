"use client";

import React from "react";
import { AlertTriangle, CheckCircle2, Loader2, ShieldAlert, Wrench } from "lucide-react";
import type { RiskLevel } from "@/lib/types";

export function PageHeader({
  badge,
  title,
  subtitle,
  rightSlot,
}: {
  badge?: string;
  title: string;
  subtitle: string;
  rightSlot?: React.ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-col gap-3 border-b border-slate-800/80 pb-5 sm:flex-row sm:items-end sm:justify-between">
      <div>
        {badge && (
          <span className="mb-2 inline-flex items-center gap-1.5 rounded-full border border-blue-500/30 bg-blue-500/10 px-2.5 py-0.5 text-xs font-medium tracking-wide text-blue-300">
            {badge}
          </span>
        )}
        <h1 className="text-2xl font-bold tracking-tight text-slate-100 sm:text-3xl">{title}</h1>
        <p className="mt-1 text-sm text-slate-400">{subtitle}</p>
      </div>
      {rightSlot && <div className="shrink-0">{rightSlot}</div>}
    </div>
  );
}

export function KpiCard({
  label,
  value,
  subtext,
  icon,
  accent = "blue",
}: {
  label: string;
  value: string | number;
  subtext?: string;
  icon?: React.ReactNode;
  accent?: "blue" | "emerald" | "red" | "amber" | "cyan";
}) {
  const accentStyles: Record<string, string> = {
    blue: "border-blue-500/20 bg-blue-500/10 text-blue-400",
    emerald: "border-emerald-500/20 bg-emerald-500/10 text-emerald-400",
    red: "border-red-500/20 bg-red-500/10 text-red-400",
    amber: "border-amber-500/20 bg-amber-500/10 text-amber-400",
    cyan: "border-cyan-500/20 bg-cyan-500/10 text-cyan-400",
  };

  return (
    <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4 shadow-sm transition hover:border-slate-700">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{label}</p>
          <p className="mt-2 text-2xl font-bold tracking-tight text-slate-100">{value}</p>
          {subtext && <p className="mt-1 text-xs text-slate-400">{subtext}</p>}
        </div>
        {icon && (
          <div className={`rounded-lg border p-2.5 ${accentStyles[accent]}`}>{icon}</div>
        )}
      </div>
    </div>
  );
}

export function RiskBadge({ risk }: { risk: RiskLevel }) {
  const styles: Record<RiskLevel, string> = {
    Low: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    Moderate: "border-amber-500/30 bg-amber-500/10 text-amber-300",
    High: "border-orange-500/30 bg-orange-500/10 text-orange-300",
    Critical: "border-red-500/40 bg-red-500/15 text-red-300",
  };

  const icons: Record<RiskLevel, React.ReactNode> = {
    Low: <CheckCircle2 className="h-3.5 w-3.5" />,
    Moderate: <Wrench className="h-3.5 w-3.5" />,
    High: <AlertTriangle className="h-3.5 w-3.5" />,
    Critical: <ShieldAlert className="h-3.5 w-3.5" />,
  };

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${styles[risk]}`}
    >
      {icons[risk]}
      {risk} Risk
    </span>
  );
}

export function LoadingState({ message = "Loading telemetry and model artifacts..." }: { message?: string }) {
  return (
    <div className="flex min-h-[320px] flex-col items-center justify-center rounded-xl border border-slate-800 bg-slate-900/50 p-8 text-center">
      <Loader2 className="h-8 w-8 animate-spin text-blue-400" />
      <p className="mt-3 text-sm font-medium text-slate-300">{message}</p>
    </div>
  );
}

export function ErrorState({
  title = "Unable to connect to Predictive Maintenance API",
  error,
  onRetry,
}: {
  title?: string;
  error: string;
  onRetry?: () => void;
}) {
  return (
    <div className="rounded-xl border border-red-500/30 bg-red-950/25 p-6">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-red-400" />
        <div className="flex-1">
          <h3 className="text-sm font-semibold text-red-200">{title}</h3>
          <p className="mt-1 text-sm text-red-300/90">{error}</p>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 rounded-lg border border-red-500/40 bg-red-500/15 px-3 py-1.5 text-xs font-medium text-red-200 transition hover:bg-red-500/25"
            >
              Retry Connection
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
