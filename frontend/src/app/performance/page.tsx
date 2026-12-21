"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Award, CheckCircle2, Gauge, Layers, Target } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ErrorState, KpiCard, LoadingState, PageHeader } from "@/components/UiPrimitives";
import { fetchModelPerformance } from "@/lib/api";
import type { ModelPerformanceResponse } from "@/lib/types";

export default function ModelPerformancePage() {
  const [data, setData] = useState<ModelPerformanceResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(() => {
    setLoading(true);
    setError(null);
    fetchModelPerformance()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load evaluation metrics"))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (loading) return <LoadingState message="Loading model comparison and test evaluation metrics..." />;
  if (error || !data) return <ErrorState error={error || "No performance payload"} onRetry={loadData} />;

  const { test_metrics: tm, confusion_matrix: cm } = data;

  return (
    <div className="space-y-6">
      <PageHeader
        badge="Evaluation & Benchmarks"
        title="Model Performance & Threshold Analysis"
        subtitle={`Untouched 20% test evaluation (n=${data.split_summary.test.rows.toLocaleString()}) and validation comparison across 9 candidate pipelines.`}
        rightSlot={
          <div className="rounded-xl border border-blue-500/30 bg-blue-500/10 px-4 py-2 text-right">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-blue-300">Selected Winner</p>
            <p className="text-sm font-bold text-white">
              {data.selected_model} · Thr {data.selected_threshold.toFixed(2)}
            </p>
          </div>
        }
      />

      {/* Primary Test Metrics KPIs */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
        <KpiCard label="Accuracy" value={`${(tm.accuracy * 100).toFixed(2)}%`} accent="blue" />
        <KpiCard label="Precision" value={`${(tm.precision * 100).toFixed(2)}%`} accent="cyan" />
        <KpiCard label="Recall" value={`${(tm.recall * 100).toFixed(2)}%`} accent="emerald" />
        <KpiCard label="F1 Score" value={tm.f1_score.toFixed(4)} accent="blue" />
        <KpiCard label="F2 Score" value={tm.f2_score.toFixed(4)} subtext="Primary target" accent="amber" />
        <KpiCard label="ROC-AUC" value={tm.roc_auc.toFixed(4)} accent="emerald" />
        <KpiCard label="PR-AUC" value={tm.pr_auc.toFixed(4)} accent="cyan" />
      </div>

      {/* Split Summary + Confusion Matrix */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5 lg:col-span-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-slate-100">Test Confusion Matrix</h3>
              <p className="text-xs text-slate-400">
                Evaluated once at decision threshold {data.selected_threshold.toFixed(2)}
              </p>
            </div>
            <Target className="h-4 w-4 text-blue-400" />
          </div>

          <div className="grid grid-cols-2 gap-3 text-center">
            <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/10 p-4">
              <p className="text-xs font-medium text-emerald-300">True Negative (TN)</p>
              <p className="mt-1 text-2xl font-bold text-white">{cm.tn.toLocaleString()}</p>
              <p className="mt-1 text-[11px] text-slate-400">Correctly predicted normal</p>
            </div>
            <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 p-4">
              <p className="text-xs font-medium text-amber-300">False Positive (FP)</p>
              <p className="mt-1 text-2xl font-bold text-white">{cm.fp.toLocaleString()}</p>
              <p className="mt-1 text-[11px] text-slate-400">False maintenance alert</p>
            </div>
            <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4">
              <p className="text-xs font-medium text-rose-300">False Negative (FN)</p>
              <p className="mt-1 text-2xl font-bold text-white">{cm.fn.toLocaleString()}</p>
              <p className="mt-1 text-[11px] text-slate-400">Missed failures</p>
            </div>
            <div className="rounded-xl border border-blue-500/30 bg-blue-500/15 p-4">
              <p className="text-xs font-medium text-blue-300">True Positive (TP)</p>
              <p className="mt-1 text-2xl font-bold text-white">{cm.tp.toLocaleString()}</p>
              <p className="mt-1 text-[11px] text-slate-400">Caught failures early</p>
            </div>
          </div>

          <div className="mt-4 grid grid-cols-3 gap-2 border-t border-slate-800 pt-3 text-xs">
            <div className="rounded-lg bg-slate-950/70 p-2.5">
              <p className="text-slate-400">Train (60%)</p>
              <p className="font-semibold text-slate-100">
                {data.split_summary.train.rows.toLocaleString()} ({data.split_summary.train.failures} fail)
              </p>
            </div>
            <div className="rounded-lg bg-slate-950/70 p-2.5">
              <p className="text-slate-400">Validation (20%)</p>
              <p className="font-semibold text-slate-100">
                {data.split_summary.validation.rows.toLocaleString()} ({data.split_summary.validation.failures} fail)
              </p>
            </div>
            <div className="rounded-lg bg-slate-950/70 p-2.5">
              <p className="text-slate-400">Test (20%)</p>
              <p className="font-semibold text-slate-100">
                {data.split_summary.test.rows.toLocaleString()} ({data.split_summary.test.failures} fail)
              </p>
            </div>
          </div>
        </div>

        {/* Threshold Sweep Chart */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5 lg:col-span-7">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-slate-100">Validation Threshold Comparison</h3>
              <p className="text-xs text-slate-400">{data.threshold_criteria}</p>
            </div>
            <Gauge className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.threshold_sweep} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="threshold" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 1]} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: 8 }} />
                <Legend />
                <ReferenceLine
                  x={data.selected_threshold}
                  stroke="#ef4444"
                  strokeDasharray="4 4"
                  label={{ value: `Selected ${data.selected_threshold}`, fill: "#fca5a5", fontSize: 11 }}
                />
                <Line type="monotone" dataKey="precision" name="Precision" stroke="#38bdf8" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="recall" name="Recall" stroke="#f59e0b" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="f1_score" name="F1 Score" stroke="#a78bfa" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="f2_score" name="F2 Score" stroke="#10b981" dot={false} strokeWidth={2.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* ROC & PR Curves */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
          <div className="mb-4">
            <h3 className="text-base font-semibold text-slate-100">
              Test ROC Curve (AUC = {tm.roc_auc.toFixed(4)})
            </h3>
            <p className="text-xs text-slate-400">True Positive Rate vs False Positive Rate across thresholds</p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.roc_curve} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="fpr" type="number" domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                <YAxis type="number" domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: 8 }} />
                <Line type="monotone" dataKey="tpr" name="TPR" stroke="#3b82f6" dot={false} strokeWidth={2.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
          <div className="mb-4">
            <h3 className="text-base font-semibold text-slate-100">
              Test Precision-Recall Curve (PR-AUC = {tm.pr_auc.toFixed(4)})
            </h3>
            <p className="text-xs text-slate-400">
              Critical evaluation curve for imbalanced failure detection
            </p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.pr_curve} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="recall" type="number" domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                <YAxis type="number" domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: 8 }} />
                <Line type="monotone" dataKey="precision" name="Precision" stroke="#10b981" dot={false} strokeWidth={2.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Train vs Validation vs Test Summary Strip */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
        <div className="mb-3 flex items-center gap-2">
          <Layers className="h-4 w-4 text-blue-400" />
          <h3 className="text-base font-semibold text-slate-100">
            Selected Model Split Consistency ({data.selected_model} @ Threshold {data.selected_threshold.toFixed(2)})
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3 font-medium">Dataset Split</th>
                <th className="px-2 py-2 font-medium">Accuracy</th>
                <th className="px-2 py-2 font-medium">Precision</th>
                <th className="px-2 py-2 font-medium">Recall</th>
                <th className="px-2 py-2 font-medium">F1 Score</th>
                <th className="px-2 py-2 font-medium">F2 Score</th>
                <th className="px-2 py-2 font-medium">ROC-AUC</th>
                <th className="pl-2 py-2 font-medium">PR-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {[
                { name: "Train (60%)", m: data.train_metrics_at_threshold },
                { name: "Validation (20%)", m: data.validation_metrics_at_threshold },
                { name: "Test (20% Untouched)", m: data.test_metrics },
              ].map((row) => (
                <tr key={row.name} className="hover:bg-slate-800/30">
                  <td className="py-2.5 pr-3 font-sans font-semibold text-slate-200">{row.name}</td>
                  <td className="px-2 py-2.5">{(row.m.accuracy * 100).toFixed(2)}%</td>
                  <td className="px-2 py-2.5">{(row.m.precision * 100).toFixed(2)}%</td>
                  <td className="px-2 py-2.5">{(row.m.recall * 100).toFixed(2)}%</td>
                  <td className="px-2 py-2.5">{row.m.f1_score.toFixed(4)}</td>
                  <td className="px-2 py-2.5">{row.m.f2_score.toFixed(4)}</td>
                  <td className="px-2 py-2.5">{row.m.roc_auc.toFixed(4)}</td>
                  <td className="pl-2 py-2.5">{row.m.pr_auc.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 9-Model Comparison Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h3 className="text-base font-semibold text-slate-100">9-Model Benchmark Comparison</h3>
            <p className="text-xs text-slate-400">
              Ranked by Validation PR-AUC ({data.selection_criteria}) at default 0.50 cutoff prior to threshold tuning
            </p>
          </div>
          <Award className="h-4 w-4 text-amber-400" />
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2.5 pr-3 font-medium">Model</th>
                <th className="px-2 py-2.5 font-medium">Imbalance Handling</th>
                <th className="px-2 py-2.5 font-medium">Val PR-AUC</th>
                <th className="px-2 py-2.5 font-medium">Val ROC-AUC</th>
                <th className="px-2 py-2.5 font-medium">Val F2</th>
                <th className="px-2 py-2.5 font-medium">Val F1</th>
                <th className="px-2 py-2.5 font-medium">Val Recall</th>
                <th className="pl-2 py-2.5 font-medium">Val Precision</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.model_comparison.map((row) => {
                const isWinner = row.model === data.selected_model;
                return (
                  <tr
                    key={row.model}
                    className={isWinner ? "bg-blue-500/10" : "hover:bg-slate-800/30"}
                  >
                    <td className="py-2.5 pr-3 font-semibold text-slate-100">
                      <span className="inline-flex items-center gap-1.5">
                        {isWinner && <CheckCircle2 className="h-3.5 w-3.5 text-blue-400" />}
                        {row.model}
                      </span>
                    </td>
                    <td className="px-2 py-2.5 text-slate-300">{row.strategy}</td>
                    <td className="px-2 py-2.5 font-mono font-bold text-cyan-300">
                      {row.val_pr_auc.toFixed(4)}
                    </td>
                    <td className="px-2 py-2.5 font-mono text-slate-200">{row.val_roc_auc.toFixed(4)}</td>
                    <td className="px-2 py-2.5 font-mono text-slate-200">{row.val_f2_score.toFixed(4)}</td>
                    <td className="px-2 py-2.5 font-mono text-slate-200">{row.val_f1_score.toFixed(4)}</td>
                    <td className="px-2 py-2.5 font-mono text-slate-200">
                      {(row.val_recall * 100).toFixed(1)}%
                    </td>
                    <td className="pl-2 py-2.5 font-mono text-slate-200">
                      {(row.val_precision * 100).toFixed(1)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
