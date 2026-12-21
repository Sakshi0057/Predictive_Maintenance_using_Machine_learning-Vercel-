"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  AlertOctagon,
  ArrowRight,
  CheckCircle2,
  Database,
  Info,
  Percent,
  Sliders,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ErrorState, KpiCard, LoadingState, PageHeader } from "@/components/UiPrimitives";
import { fetchDashboard } from "@/lib/api";
import type { DashboardResponse } from "@/lib/types";

function corrCellColor(val: number): string {
  if (val >= 0.6) return "bg-blue-600/80 text-white";
  if (val >= 0.25) return "bg-blue-500/45 text-blue-100";
  if (val > 0.05) return "bg-blue-500/20 text-slate-200";
  if (val <= -0.6) return "bg-rose-600/75 text-white";
  if (val <= -0.25) return "bg-rose-500/40 text-rose-100";
  if (val < -0.05) return "bg-rose-500/20 text-slate-200";
  return "bg-slate-800/70 text-slate-400";
}

export default function HomeDashboardPage() {
  const [data, setData] = useState<DashboardResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(() => {
    setLoading(true);
    setError(null);
    fetchDashboard()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load dashboard data"))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (loading) return <LoadingState message="Loading dataset statistics and fleet telemetry..." />;
  if (error || !data) return <ErrorState error={error || "No dashboard payload"} onRetry={loadData} />;

  const { dataset_info } = data;

  return (
    <div className="space-y-6">
      <PageHeader
        badge="Industrial Predictive Analytics"
        title="Equipment Health & Telemetry Overview"
        subtitle="AI-powered predictive maintenance system trained on the UCI AI4I 2020 dataset to detect impending machine failures before unplanned downtime."
        rightSlot={
          <Link
            href="/predict"
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-500"
          >
            Run Live Diagnostics
            <ArrowRight className="h-4 w-4" />
          </Link>
        }
      />

      {/* Project Introduction & Prototype Notice */}
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-2">
          <div className="flex items-start gap-3">
            <Info className="mt-0.5 h-5 w-5 shrink-0 text-blue-400" />
            <div>
              <h2 className="text-sm font-semibold text-slate-100">Operational Objective & Dataset Profile</h2>
              <p className="mt-1.5 text-sm leading-relaxed text-slate-400">
                Maintenance engineers use this platform to evaluate machine operating conditions across six sensor
                and quality telemetry inputs: <span className="text-slate-200">Machine Type (L/M/H)</span>,{" "}
                <span className="text-slate-200">Air Temperature</span>,{" "}
                <span className="text-slate-200">Process Temperature</span>,{" "}
                <span className="text-slate-200">Rotational Speed</span>,{" "}
                <span className="text-slate-200">Torque</span>, and{" "}
                <span className="text-slate-200">Tool Wear</span>. Failure-mode flags (TWF, HDF, PWF, OSF, RNF)
                and ID columns are excluded from model training to prevent target leakage.
              </p>
              <p className="mt-2 text-xs text-amber-300/90">
                Note: Built on the synthetic {dataset_info.name} ({dataset_info.source}). Intended as an engineering
                decision-support prototype, not a certified industrial safety controller.
              </p>
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-blue-500/30 bg-gradient-to-br from-blue-950/40 to-slate-900/90 p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-blue-300">
              Production Model
            </span>
            <Sliders className="h-4 w-4 text-blue-400" />
          </div>
          <p className="mt-2 text-lg font-bold text-white">{data.selected_model}</p>
          <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="text-slate-400">Decision Threshold</span>
              <p className="mt-0.5 text-base font-bold text-cyan-300">{data.decision_threshold.toFixed(2)}</p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="text-slate-400">Test ROC-AUC</span>
              <p className="mt-0.5 text-base font-bold text-emerald-300">
                {((data.test_metrics_summary.roc_auc ?? 0) * 100).toFixed(2)}%
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Primary KPI Strip */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          label="Total Machine Records"
          value={dataset_info.total_records.toLocaleString()}
          subtext={`${dataset_info.original_columns} raw columns · ${dataset_info.input_features_count} model inputs`}
          icon={<Database className="h-5 w-5" />}
          accent="blue"
        />
        <KpiCard
          label="Normal Machines"
          value={dataset_info.normal_machines.toLocaleString()}
          subtext={`${dataset_info.normal_percentage}% healthy fleet records`}
          icon={<CheckCircle2 className="h-5 w-5" />}
          accent="emerald"
        />
        <KpiCard
          label="Failed Machines"
          value={dataset_info.failed_machines.toLocaleString()}
          subtext={`Missing values: ${dataset_info.missing_values} · Duplicates: ${dataset_info.duplicate_rows}`}
          icon={<AlertOctagon className="h-5 w-5" />}
          accent="red"
        />
        <KpiCard
          label="Failure Percentage"
          value={`${dataset_info.failure_percentage}%`}
          subtext="Severe class imbalance (~28.5:1 ratio)"
          icon={<Percent className="h-5 w-5" />}
          accent="amber"
        />
      </div>

      {/* Charts Row: Class Distribution + Failure by Machine Type */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-slate-100">Machine Failure Distribution</h3>
              <p className="text-xs text-slate-400">Target class balance across all 10,000 recorded cycles</p>
            </div>
            <Activity className="h-4 w-4 text-blue-400" />
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.target_distribution} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: 8 }}
                  formatter={(value: number, _name, props) => [
                    `${value.toLocaleString()} (${props.payload.percentage}%)`,
                    "Machines",
                  ]}
                />
                <Bar dataKey="count" radius={[8, 8, 0, 0]} maxBarSize={90}>
                  {data.target_distribution.map((entry) => (
                    <Cell key={entry.label} fill={entry.value === 0 ? "#3b82f6" : "#ef4444"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-4 grid grid-cols-5 gap-2 border-t border-slate-800 pt-3">
            {data.failure_modes.map((m) => (
              <div key={m.mode} className="rounded-lg bg-slate-950/70 p-2 text-center" title={m.description}>
                <p className="text-[11px] font-semibold text-slate-400">{m.mode}</p>
                <p className="text-sm font-bold text-slate-100">{m.count}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
          <div className="mb-4">
            <h3 className="text-base font-semibold text-slate-100">Failure Rate by Machine Type</h3>
            <p className="text-xs text-slate-400">
              Low-quality (L) machines exhibit nearly double the failure rate of High-quality (H) variants
            </p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.failure_by_type} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="type" stroke="#94a3b8" fontSize={12} tickFormatter={(v) => `Type ${v}`} />
                <YAxis stroke="#94a3b8" fontSize={12} unit="%" />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: 8 }}
                  formatter={(value: number, name: string) =>
                    name === "failure_rate_percentage" ? [`${value}%`, "Failure Rate"] : [value, name]
                  }
                />
                <Legend />
                <Bar
                  dataKey="failure_rate_percentage"
                  name="Failure Rate (%)"
                  fill="#f59e0b"
                  radius={[8, 8, 0, 0]}
                  maxBarSize={72}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-4 grid grid-cols-3 gap-2 border-t border-slate-800 pt-3 text-xs">
            {data.failure_by_type.map((item) => (
              <div key={item.type} className="rounded-lg bg-slate-950/70 p-2.5">
                <p className="font-semibold text-slate-200">
                  Type {item.type} ({item.share_percentage}%)
                </p>
                <p className="mt-0.5 text-slate-400">
                  {item.failures} failed / {item.total.toLocaleString()} units
                </p>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Correlation Heatmap + Feature Telemetry Summary */}
      <div className="grid gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
          <div className="mb-4">
            <h3 className="text-base font-semibold text-slate-100">Feature Correlation Matrix</h3>
            <p className="text-xs text-slate-400">
              Pearson correlation between operating sensors and Machine Failure
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full border-separate border-spacing-1 text-center text-xs">
              <thead>
                <tr>
                  <th className="p-1.5 text-left text-slate-400">Feature</th>
                  {data.correlation_matrix.short_labels.map((lbl) => (
                    <th key={lbl} className="p-1.5 font-medium text-slate-300">
                      {lbl}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.correlation_matrix.short_labels.map((rowLabel, rIdx) => (
                  <tr key={rowLabel}>
                    <td className="p-1.5 text-left font-medium text-slate-300 whitespace-nowrap">
                      {rowLabel}
                    </td>
                    {data.correlation_matrix.matrix[rIdx].map((val, cIdx) => (
                      <td
                        key={`${rIdx}-${cIdx}`}
                        className={`rounded-md px-2 py-2 font-mono text-[11px] font-semibold ${corrCellColor(val)}`}
                      >
                        {val.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
          <div className="mb-4">
            <h3 className="text-base font-semibold text-slate-100">Sensor Telemetry Statistics</h3>
            <p className="text-xs text-slate-400">
              Comparison of operating range and mean sensor values between normal and failed runs
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3 font-medium">Sensor</th>
                  <th className="px-2 py-2 font-medium">Range</th>
                  <th className="px-2 py-2 font-medium">Normal Mean</th>
                  <th className="pl-2 py-2 font-medium text-rose-300">Failure Mean</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {data.feature_summary.map((row) => (
                  <tr key={row.feature} className="hover:bg-slate-800/30">
                    <td className="py-2.5 pr-3 font-medium text-slate-200">{row.feature}</td>
                    <td className="px-2 py-2.5 font-mono text-slate-400">
                      {row.min} – {row.max}
                    </td>
                    <td className="px-2 py-2.5 font-mono text-slate-200">{row.normal_mean}</td>
                    <td className="pl-2 py-2.5 font-mono font-semibold text-rose-300">{row.failure_mean}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
