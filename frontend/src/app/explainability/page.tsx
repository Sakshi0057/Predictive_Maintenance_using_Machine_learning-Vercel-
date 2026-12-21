"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { BookOpen, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { ErrorState, LoadingState, PageHeader } from "@/components/UiPrimitives";
import { fetchExplainability } from "@/lib/api";
import type { ExplainabilityResponse } from "@/lib/types";

function dotColor(norm: number): string {
  // Low value -> cyan/blue, High value -> red/orange
  if (norm >= 0.7) return "#ef4444";
  if (norm >= 0.45) return "#f59e0b";
  return "#38bdf8";
}

export default function ExplainabilityPage() {
  const [data, setData] = useState<ExplainabilityResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedCaseIdx, setSelectedCaseIdx] = useState(0);

  const loadData = useCallback(() => {
    setLoading(true);
    setError(null);
    fetchExplainability()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load SHAP explainability"))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const beeswarmData = useMemo(() => {
    if (!data) return [];
    const orderMap = new Map(data.global_importance.map((g, idx) => [g.label, idx]));
    return data.summary_points.map((pt, idx) => ({
      ...pt,
      // Slight deterministic vertical jitter around feature row index for beeswarm readability
      y_pos: (orderMap.get(pt.label) ?? 0) + (((idx % 7) - 3) * 0.08),
    }));
  }, [data]);

  if (loading) return <LoadingState message="Loading SHAP global importance and sample explanations..." />;
  if (error || !data) return <ErrorState error={error || "No explainability payload"} onRetry={loadData} />;

  const activeCase = data.sample_cases[selectedCaseIdx] || data.sample_cases[0];

  return (
    <div className="space-y-6">
      <PageHeader
        badge={`SHAP ${data.explainer_type}`}
        title="Model Explainability Dashboard"
        subtitle={`Understand why the model raises or lowers failure probability across ${data.sample_size} representative test records and inspect individual predictions.`}
      />

      {/* Global Feature Importance + SHAP Summary Beeswarm Plot */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-slate-100">Global SHAP Feature Importance</h3>
              <p className="text-xs text-slate-400">
                Average absolute change in predicted failure probability caused by each sensor
              </p>
            </div>
            <Sparkles className="h-4 w-4 text-blue-400" />
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                layout="vertical"
                data={data.global_importance}
                margin={{ top: 5, right: 24, left: 20, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis type="category" dataKey="label" stroke="#cbd5e1" fontSize={12} width={135} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: 8 }}
                  formatter={(value: number, _name, props) => [
                    `${(value * 100).toFixed(2)}% avg impact (${props.payload.importance_percentage}% share)`,
                    "Mean |SHAP|",
                  ]}
                />
                <Bar dataKey="mean_abs_shap" fill="#3b82f6" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* SHAP Summary Beeswarm Plot */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-100">SHAP Summary Distribution</h3>
              <p className="text-xs text-slate-400">
                Cyan = low sensor value · Amber = mid · Red = high sensor value
              </p>
            </div>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 16, left: 10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  type="number"
                  dataKey="shap_value"
                  name="SHAP Impact"
                  stroke="#94a3b8"
                  fontSize={11}
                />
                <YAxis
                  type="number"
                  dataKey="y_pos"
                  domain={[-0.6, data.global_importance.length - 0.4]}
                  ticks={data.global_importance.map((_, i) => i)}
                  tickFormatter={(idx) => data.global_importance[idx]?.label || ""}
                  reversed
                  stroke="#cbd5e1"
                  fontSize={11}
                  width={130}
                />
                <ZAxis range={[28, 28]} />
                <ReferenceLine x={0} stroke="#64748b" />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: 8 }}
                  formatter={(_value, _name, props) => {
                    const p = props.payload;
                    return [
                      `Value: ${p.feature_value} | SHAP: ${p.shap_value >= 0 ? "+" : ""}${(
                        p.shap_value * 100
                      ).toFixed(2)}%`,
                      p.label,
                    ];
                  }}
                />
                <Scatter data={beeswarmData}>
                  {beeswarmData.map((pt, idx) => (
                    <Cell key={`${pt.feature}-${idx}`} fill={dotColor(pt.normalized_value)} fillOpacity={0.78} />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Individual Machine Explanation Selector */}
      {activeCase && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-slate-100">
                Individual Machine Prediction Explanation
              </h3>
              <p className="text-xs text-slate-400">
                Inspect how positive (red) and negative (emerald) contributions shift failure risk on real test cases
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {data.sample_cases.map((sc, idx) => (
                <button
                  key={sc.case_title}
                  type="button"
                  onClick={() => setSelectedCaseIdx(idx)}
                  className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    selectedCaseIdx === idx
                      ? "bg-blue-600 text-white"
                      : "border border-slate-700 bg-slate-950 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  {sc.case_title.replace(" (Test Set)", "")}
                </button>
              ))}
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-12">
            <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/60 p-4 lg:col-span-4">
              <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                <div>
                  <p className="text-xs text-slate-400">Predicted Failure Risk</p>
                  <p className="text-2xl font-bold text-white">
                    {(activeCase.predicted_probability * 100).toFixed(2)}%
                  </p>
                </div>
                <span
                  className={`rounded-full px-2.5 py-1 text-xs font-semibold ${
                    activeCase.actual_label === 1
                      ? "bg-red-500/20 text-red-300"
                      : "bg-emerald-500/15 text-emerald-300"
                  }`}
                >
                  Actual: {activeCase.actual_label === 1 ? "Failure (1)" : "Normal (0)"}
                </span>
              </div>
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Recorded Sensor Inputs
              </p>
              <div className="space-y-2 text-xs">
                {Object.entries(activeCase.inputs).map(([key, val]) => (
                  <div key={key} className="flex items-center justify-between">
                    <span className="text-slate-400">{key}</span>
                    <span className="font-mono font-semibold text-slate-100">{val}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="h-72 w-full lg:col-span-8">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  layout="vertical"
                  data={activeCase.contributions}
                  margin={{ top: 5, right: 24, left: 20, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                  <YAxis type="category" dataKey="label" stroke="#cbd5e1" fontSize={12} width={135} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: 8 }}
                    formatter={(val: number) => [
                      `${val >= 0 ? "+" : ""}${(val * 100).toFixed(2)}% risk contribution`,
                      "SHAP Value",
                    ]}
                  />
                  <ReferenceLine x={0} stroke="#64748b" />
                  <Bar dataKey="shap_value" radius={[4, 4, 4, 4]}>
                    {activeCase.contributions.map((entry) => (
                      <Cell key={entry.feature} fill={entry.shap_value >= 0 ? "#ef4444" : "#10b981"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Plain-Language Feature Impact Guide */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
        <div className="mb-4 flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-blue-400" />
          <div>
            <h3 className="text-base font-semibold text-slate-100">
              Non-Technical Maintenance Guide: What Each Feature Means
            </h3>
            <p className="text-xs text-slate-400">
              Plain-language breakdown of how each sensor affects machine health and failure probability
            </p>
          </div>
        </div>
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {data.feature_guides.map((guide) => {
            const rankItem = data.global_importance.find((g) => g.feature === guide.feature);
            return (
              <div
                key={guide.feature}
                className="rounded-xl border border-slate-800 bg-slate-950/60 p-4"
              >
                <div className="flex items-center justify-between">
                  <h4 className="text-sm font-semibold text-white">
                    {guide.label} ({guide.unit})
                  </h4>
                  {rankItem && (
                    <span className="rounded-full bg-blue-500/15 px-2 py-0.5 text-[11px] font-semibold text-blue-300">
                      {rankItem.importance_percentage}% impact
                    </span>
                  )}
                </div>
                <p className="mt-2 text-xs leading-relaxed text-slate-300">{guide.impact_summary}</p>
                <p className="mt-2 border-t border-slate-800 pt-2 text-xs leading-relaxed text-amber-300/90">
                  Risk Trigger: {guide.high_risk_direction}
                </p>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
