"use client";

import React, { useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Flame,
  Loader2,
  RotateCcw,
  ShieldCheck,
  Wrench,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { PageHeader, RiskBadge } from "@/components/UiPrimitives";
import { predictSingle } from "@/lib/api";
import type { SinglePredictionInput, SinglePredictionResponse } from "@/lib/types";

const INITIAL_INPUT: SinglePredictionInput = {
  type: "M",
  air_temperature: 298.2,
  process_temperature: 308.7,
  rotational_speed: 1550,
  torque: 38.0,
  tool_wear: 25,
};

const NORMAL_SAMPLE: SinglePredictionInput = {
  type: "M",
  air_temperature: 298.2,
  process_temperature: 308.7,
  rotational_speed: 1550,
  torque: 38.0,
  tool_wear: 25,
};

const HIGH_RISK_SAMPLE: SinglePredictionInput = {
  type: "L",
  air_temperature: 303.5,
  process_temperature: 311.2,
  rotational_speed: 1290,
  torque: 64.5,
  tool_wear: 215,
};

export default function SinglePredictionPage() {
  const [form, setForm] = useState<SinglePredictionInput>(INITIAL_INPUT);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SinglePredictionResponse | null>(null);

  const handleNumberChange = (field: keyof Omit<SinglePredictionInput, "type">, raw: string) => {
    const parsed = raw === "" ? NaN : Number(raw);
    setForm((prev) => ({ ...prev, [field]: parsed }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (
      Number.isNaN(form.air_temperature) ||
      Number.isNaN(form.process_temperature) ||
      Number.isNaN(form.rotational_speed) ||
      Number.isNaN(form.torque) ||
      Number.isNaN(form.tool_wear)
    ) {
      setError("Please fill in valid numeric values for all five sensor inputs.");
      return;
    }

    setLoading(true);
    try {
      const response = await predictSingle(form);
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction request failed");
    } finally {
      setLoading(false);
    }
  };

  const handleLoadSample = (sample: SinglePredictionInput) => {
    setForm({ ...sample });
    setError(null);
  };

  const handleReset = () => {
    setForm({ ...INITIAL_INPUT });
    setResult(null);
    setError(null);
  };

  const probabilityPct = result ? (result.failure_probability * 100).toFixed(2) : "0.00";
  const thresholdPct = result ? (result.threshold_used * 100).toFixed(0) : "41";

  return (
    <div className="space-y-6">
      <PageHeader
        badge="Real-Time Unit Diagnostics"
        title="Single Machine Health Prediction"
        subtitle="Enter operating conditions and sensor telemetry to predict machine failure probability, risk tier, maintenance action, and live SHAP drivers."
      />

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Input Form */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5 lg:col-span-5">
          <div className="mb-4 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => handleLoadSample(NORMAL_SAMPLE)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-1.5 text-xs font-medium text-emerald-300 transition hover:bg-emerald-500/20"
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              Load Normal Sample
            </button>
            <button
              type="button"
              onClick={() => handleLoadSample(HIGH_RISK_SAMPLE)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 transition hover:bg-rose-500/20"
            >
              <Flame className="h-3.5 w-3.5" />
              Load High-Risk Sample
            </button>
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:bg-slate-700"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label htmlFor="machine-type" className="block text-xs font-semibold uppercase tracking-wider text-slate-300">
                Machine Type (Quality Variant)
              </label>
              <div className="mt-2 grid grid-cols-3 gap-2">
                {(["L", "M", "H"] as const).map((variant) => (
                  <button
                    key={variant}
                    type="button"
                    onClick={() => setForm((p) => ({ ...p, type: variant }))}
                    className={`rounded-lg border py-2.5 text-sm font-semibold transition ${
                      form.type === variant
                        ? "border-blue-500 bg-blue-600/20 text-blue-200"
                        : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                    }`}
                  >
                    Type {variant}
                  </button>
                ))}
              </div>
              <select
                id="machine-type"
                aria-label="Machine Type"
                value={form.type}
                onChange={(e) => setForm((p) => ({ ...p, type: e.target.value as "L" | "M" | "H" }))}
                className="sr-only"
              >
                <option value="L">L</option>
                <option value="M">M</option>
                <option value="H">H</option>
              </select>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label htmlFor="air-temp" className="block text-xs font-medium text-slate-300">
                  Air Temperature [K]
                </label>
                <input
                  id="air-temp"
                  type="number"
                  step="0.1"
                  value={Number.isNaN(form.air_temperature) ? "" : form.air_temperature}
                  onChange={(e) => handleNumberChange("air_temperature", e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-blue-500 focus:outline-none"
                />
                <span className="mt-1 block text-[11px] text-slate-500">Valid range: 250–400 K</span>
              </div>

              <div>
                <label htmlFor="process-temp" className="block text-xs font-medium text-slate-300">
                  Process Temperature [K]
                </label>
                <input
                  id="process-temp"
                  type="number"
                  step="0.1"
                  value={Number.isNaN(form.process_temperature) ? "" : form.process_temperature}
                  onChange={(e) => handleNumberChange("process_temperature", e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-blue-500 focus:outline-none"
                />
                <span className="mt-1 block text-[11px] text-slate-500">Valid range: 250–450 K</span>
              </div>

              <div>
                <label htmlFor="rot-speed" className="block text-xs font-medium text-slate-300">
                  Rotational Speed [rpm]
                </label>
                <input
                  id="rot-speed"
                  type="number"
                  step="1"
                  value={Number.isNaN(form.rotational_speed) ? "" : form.rotational_speed}
                  onChange={(e) => handleNumberChange("rotational_speed", e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-blue-500 focus:outline-none"
                />
                <span className="mt-1 block text-[11px] text-slate-500">Valid range: 1–10,000 rpm</span>
              </div>

              <div>
                <label htmlFor="torque" className="block text-xs font-medium text-slate-300">
                  Torque [Nm]
                </label>
                <input
                  id="torque"
                  type="number"
                  step="0.1"
                  value={Number.isNaN(form.torque) ? "" : form.torque}
                  onChange={(e) => handleNumberChange("torque", e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-blue-500 focus:outline-none"
                />
                <span className="mt-1 block text-[11px] text-slate-500">Valid range: 0–500 Nm</span>
              </div>
            </div>

            <div>
              <label htmlFor="tool-wear" className="block text-xs font-medium text-slate-300">
                Tool Wear [min]
              </label>
              <input
                id="tool-wear"
                type="number"
                step="1"
                value={Number.isNaN(form.tool_wear) ? "" : form.tool_wear}
                onChange={(e) => handleNumberChange("tool_wear", e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-blue-500 focus:outline-none"
              />
              <span className="mt-1 block text-[11px] text-slate-500">Valid range: 0–1,000 min</span>
            </div>

            {error && (
              <div className="flex items-start gap-2 rounded-lg border border-red-500/40 bg-red-950/40 p-3 text-xs text-red-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
                <span>{error}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Activity className="h-4 w-4" />}
              {loading ? "Analyzing Machine Telemetry..." : "Predict Machine Health"}
            </button>
          </form>
        </div>

        {/* Prediction Result & SHAP Waterfall Chart */}
        <div className="space-y-6 lg:col-span-7">
          {!result ? (
            <div className="flex h-full min-h-[420px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-8 text-center">
              <Activity className="h-10 w-10 text-blue-400/80" />
              <h3 className="mt-3 text-base font-semibold text-slate-200">Ready for Unit Scoring</h3>
              <p className="mt-1 max-w-md text-sm text-slate-400">
                Adjust the sensor telemetry parameters or load one of the quick presets, then click{" "}
                <span className="font-medium text-blue-300">Predict Machine Health</span> to run live inference
                and SHAP explainability.
              </p>
            </div>
          ) : (
            <>
              {/* Outcome Card */}
              <div
                className={`rounded-xl border p-6 ${
                  result.prediction === "Failure"
                    ? "border-red-500/40 bg-gradient-to-br from-red-950/35 to-slate-900/95"
                    : "border-emerald-500/35 bg-gradient-to-br from-emerald-950/25 to-slate-900/95"
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2.5">
                      {result.prediction === "Failure" ? (
                        <AlertTriangle className="h-6 w-6 text-red-400" />
                      ) : (
                        <CheckCircle2 className="h-6 w-6 text-emerald-400" />
                      )}
                      <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Prediction Verdict
                      </span>
                    </div>
                    <h2 className="mt-1 text-3xl font-bold text-white">
                      {result.prediction === "Failure" ? "Failure Predicted" : "Normal Operation"}
                    </h2>
                    <p className="mt-1 text-xs text-slate-400">
                      Model: {result.selected_model} · Decision threshold: {(result.threshold_used * 100).toFixed(0)}%
                    </p>
                  </div>

                  <div className="text-right">
                    <RiskBadge risk={result.risk_level} />
                    <p className="mt-2 text-3xl font-extrabold tracking-tight text-white">
                      {probabilityPct}%
                    </p>
                    <p className="text-xs text-slate-400">Failure Probability</p>
                  </div>
                </div>

                {/* Probability Gauge Bar */}
                <div className="mt-5">
                  <div className="relative h-3 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full transition-all duration-500 ${
                        result.risk_level === "Critical"
                          ? "bg-red-500"
                          : result.risk_level === "High"
                          ? "bg-orange-500"
                          : result.risk_level === "Moderate"
                          ? "bg-amber-400"
                          : "bg-emerald-500"
                      }`}
                      style={{ width: `${Math.min(100, Math.max(2, result.failure_probability * 100))}%` }}
                    />
                  </div>
                  <div className="mt-1.5 flex justify-between text-[11px] text-slate-400">
                    <span>0% Safe</span>
                    <span className="text-cyan-300">Decision Threshold ({thresholdPct}%)</span>
                    <span>100% Certain Failure</span>
                  </div>
                </div>

                <div className="mt-4 flex items-start gap-3 rounded-lg border border-slate-800/80 bg-slate-950/60 p-3.5">
                  <Wrench className="mt-0.5 h-4 w-4 shrink-0 text-blue-400" />
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Recommended Maintenance Action
                    </p>
                    <p className="mt-0.5 text-sm font-medium text-slate-100">{result.suggested_action}</p>
                  </div>
                </div>
              </div>

              {/* SHAP Chart */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-base font-semibold text-slate-100">
                      SHAP Feature Contributions (This Machine)
                    </h3>
                    <p className="text-xs text-slate-400">
                      Red bars push failure probability upward; emerald bars push risk downward from baseline (
                      {(result.shap_base_value * 100).toFixed(1)}%)
                    </p>
                  </div>
                </div>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      layout="vertical"
                      data={result.shap_contributions}
                      margin={{ top: 5, right: 24, left: 20, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                      <YAxis
                        type="category"
                        dataKey="label"
                        stroke="#cbd5e1"
                        fontSize={12}
                        width={130}
                      />
                      <Tooltip
                        contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", borderRadius: 8 }}
                        formatter={(val: number) => [
                          `${val >= 0 ? "+" : ""}${(val * 100).toFixed(2)}% prob impact`,
                          "SHAP Value",
                        ]}
                      />
                      <ReferenceLine x={0} stroke="#64748b" />
                      <Bar dataKey="shap_value" radius={[4, 4, 4, 4]}>
                        {result.shap_contributions.map((entry) => (
                          <Cell
                            key={entry.feature}
                            fill={entry.shap_value >= 0 ? "#ef4444" : "#10b981"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="mt-3 grid gap-2 sm:grid-cols-2">
                  {result.shap_contributions.map((c) => (
                    <div
                      key={c.feature}
                      className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs"
                    >
                      <span className="text-slate-300">
                        {c.label}: <strong className="text-white">{c.value}</strong>
                      </span>
                      <span
                        className={`font-mono font-semibold ${
                          c.shap_value >= 0 ? "text-red-400" : "text-emerald-400"
                        }`}
                      >
                        {c.shap_value >= 0 ? "+" : ""}
                        {(c.shap_value * 100).toFixed(2)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
