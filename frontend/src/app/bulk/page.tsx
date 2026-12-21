"use client";

import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Loader2,
  Upload,
} from "lucide-react";
import { KpiCard, PageHeader, RiskBadge } from "@/components/UiPrimitives";
import { predictBulkCsv } from "@/lib/api";
import type { BulkPredictionResponse } from "@/lib/types";

const REQUIRED_COLUMNS = [
  "Type",
  "Air temperature [K]",
  "Process temperature [K]",
  "Rotational speed [rpm]",
  "Torque [Nm]",
  "Tool wear [min]",
];

const SAMPLE_CSV_CONTENT = [
  REQUIRED_COLUMNS.join(","),
  "M,298.2,308.7,1550,38.0,25",
  "L,303.5,311.2,1290,64.5,215",
  "H,299.1,309.4,1480,45.2,110",
  "L,304.2,312.0,1240,68.0,225",
].join("\n");

export default function BulkPredictionPage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BulkPredictionResponse | null>(null);
  const [filterMode, setFilterMode] = useState<"all" | "Failure" | "Normal">("all");

  const filteredRows = useMemo(() => {
    if (!result) return [];
    if (filterMode === "all") return result.results;
    return result.results.filter((row) => row.prediction === filterMode);
  }, [result, filterMode]);

  const handleFileChange = (file: File | null) => {
    setSelectedFile(file);
    setError(null);
  };

  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setError("Please select a .csv file to upload first.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const response = await predictBulkCsv(selectedFile);
      setResult(response);
      setFilterMode("all");
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : "Bulk prediction failed");
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadSample = () => {
    const blob = new Blob([SAMPLE_CSV_CONTENT], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", "sample_machines.csv");
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const handleDownloadResults = () => {
    if (!result) return;
    const headers = [
      "row_number",
      ...REQUIRED_COLUMNS,
      "failure_probability",
      "prediction",
      "risk_level",
      "suggested_action",
    ];
    const rows = result.results.map((r) =>
      [
        r.row_number,
        r.type,
        r.air_temperature,
        r.process_temperature,
        r.rotational_speed,
        r.torque,
        r.tool_wear,
        r.failure_probability,
        r.prediction,
        r.risk_level,
        `"${r.suggested_action.replace(/"/g, '""')}"`,
      ].join(",")
    );
    const csvText = [headers.join(","), ...rows].join("\n");
    const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", "predictive_maintenance_results.csv");
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <PageHeader
        badge="Batch Fleet Diagnostics"
        title="Bulk CSV Machine Failure Scoring"
        subtitle="Upload fleet telemetry CSV files to validate schemas, score all valid machine records, inspect failure risks, and export actionable maintenance schedules."
        rightSlot={
          <button
            type="button"
            onClick={handleDownloadSample}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-semibold text-slate-200 transition hover:border-blue-500/50 hover:bg-slate-800"
          >
            <Download className="h-4 w-4 text-blue-400" />
            Download Sample CSV
          </button>
        }
      />

      <div className="grid gap-6 lg:grid-cols-12">
        <form
          onSubmit={handleUploadSubmit}
          className="rounded-xl border border-slate-800 bg-slate-900/75 p-5 lg:col-span-7"
        >
          <h2 className="text-sm font-semibold text-slate-100">Upload Telemetry CSV</h2>
          <p className="mt-1 text-xs text-slate-400">
            Invalid rows or out-of-range sensor values are automatically flagged and rejected before scoring.
          </p>

          <label
            htmlFor="csv-file-input"
            className="mt-4 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/60 p-8 text-center transition hover:border-blue-500/60 hover:bg-slate-900/80"
          >
            <Upload className="h-8 w-8 text-blue-400" />
            <p className="mt-2 text-sm font-medium text-slate-200">
              {selectedFile ? selectedFile.name : "Click to browse a .csv file"}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              {selectedFile
                ? `${(selectedFile.size / 1024).toFixed(1)} KB selected`
                : "UTF-8 CSV with the 6 required sensor columns"}
            </p>
            <input
              id="csv-file-input"
              type="file"
              accept=".csv,text/csv"
              className="sr-only"
              onChange={(e) => handleFileChange(e.target.files?.[0] ?? null)}
            />
          </label>

          {error && (
            <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-red-500/40 bg-red-950/40 p-3.5 text-xs text-red-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
              <span>{error}</span>
            </div>
          )}

          <div className="mt-4 flex flex-wrap items-center gap-3">
            <button
              type="submit"
              disabled={loading || !selectedFile}
              className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileSpreadsheet className="h-4 w-4" />}
              {loading ? "Validating & Scoring..." : "Run Bulk Prediction"}
            </button>

            {result && (
              <button
                type="button"
                onClick={handleDownloadResults}
                className="inline-flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-4 py-2.5 text-sm font-semibold text-emerald-300 transition hover:bg-emerald-500/25"
              >
                <Download className="h-4 w-4" />
                Download Results CSV
              </button>
            )}
          </div>
        </form>

        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5 lg:col-span-5">
          <h2 className="text-sm font-semibold text-slate-100">Required CSV Column Schema</h2>
          <p className="mt-1 text-xs text-slate-400">
            Headers must match these exact column names (extra ID columns are ignored cleanly):
          </p>
          <ul className="mt-3 space-y-2 text-xs">
            {REQUIRED_COLUMNS.map((col) => (
              <li
                key={col}
                className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2"
              >
                <code className="font-mono text-blue-300">{col}</code>
                <span className="text-slate-400">
                  {col === "Type" ? "L / M / H" : "Finite numeric"}
                </span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {result && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              label="Total Valid Rows"
              value={result.valid_rows_count}
              subtext={`Out of ${result.total_rows_uploaded} uploaded rows`}
              icon={<FileSpreadsheet className="h-5 w-5" />}
              accent="blue"
            />
            <KpiCard
              label="Normal Predictions"
              value={result.normal_predictions}
              subtext="Below failure threshold"
              icon={<CheckCircle2 className="h-5 w-5" />}
              accent="emerald"
            />
            <KpiCard
              label="Failure Predictions"
              value={result.failure_predictions}
              subtext={`Threshold >= ${(result.threshold_used * 100).toFixed(0)}%`}
              icon={<AlertTriangle className="h-5 w-5" />}
              accent="red"
            />
            <KpiCard
              label="Rejected Invalid Rows"
              value={result.invalid_rows_count}
              subtext={result.invalid_rows_count > 0 ? "Review row errors below" : "All rows passed validation"}
              accent={result.invalid_rows_count > 0 ? "amber" : "cyan"}
            />
          </div>

          {result.invalid_rows.length > 0 && (
            <div className="rounded-xl border border-amber-500/35 bg-amber-950/25 p-4">
              <h3 className="text-sm font-semibold text-amber-200">
                Rejected Rows ({result.invalid_rows.length})
              </h3>
              <ul className="mt-2 space-y-1 text-xs text-amber-300/90">
                {result.invalid_rows.map((err) => (
                  <li key={err.row_number}>
                    Row {err.row_number}: {err.error}
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-base font-semibold text-slate-100">Scored Machine Records</h3>
                <p className="text-xs text-slate-400">
                  Scored by {result.selected_model} at threshold {(result.threshold_used * 100).toFixed(0)}%
                </p>
              </div>
              <div className="flex gap-2">
                {(["all", "Failure", "Normal"] as const).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => setFilterMode(mode)}
                    className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                      filterMode === mode
                        ? "bg-blue-600 text-white"
                        : "border border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {mode === "all" ? `All (${result.results.length})` : mode}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2.5 pr-3 font-medium">Row</th>
                    <th className="px-2 py-2.5 font-medium">Type</th>
                    <th className="px-2 py-2.5 font-medium">Air / Proc [K]</th>
                    <th className="px-2 py-2.5 font-medium">Speed [rpm]</th>
                    <th className="px-2 py-2.5 font-medium">Torque [Nm]</th>
                    <th className="px-2 py-2.5 font-medium">Wear [min]</th>
                    <th className="px-2 py-2.5 font-medium">Failure Prob</th>
                    <th className="px-2 py-2.5 font-medium">Prediction</th>
                    <th className="px-2 py-2.5 font-medium">Risk Tier</th>
                    <th className="pl-2 py-2.5 font-medium">Maintenance Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {filteredRows.map((row) => (
                    <tr key={row.row_number} className="hover:bg-slate-800/35">
                      <td className="py-2.5 pr-3 font-mono text-slate-400">#{row.row_number}</td>
                      <td className="px-2 py-2.5 font-semibold text-slate-200">{row.type}</td>
                      <td className="px-2 py-2.5 font-mono text-slate-300">
                        {row.air_temperature} / {row.process_temperature}
                      </td>
                      <td className="px-2 py-2.5 font-mono text-slate-300">{row.rotational_speed}</td>
                      <td className="px-2 py-2.5 font-mono text-slate-300">{row.torque}</td>
                      <td className="px-2 py-2.5 font-mono text-slate-300">{row.tool_wear}</td>
                      <td className="px-2 py-2.5 font-mono font-semibold text-white">
                        {(row.failure_probability * 100).toFixed(2)}%
                      </td>
                      <td className="px-2 py-2.5">
                        <span
                          className={`rounded-md px-2 py-0.5 font-semibold ${
                            row.prediction === "Failure"
                              ? "bg-red-500/20 text-red-300"
                              : "bg-emerald-500/15 text-emerald-300"
                          }`}
                        >
                          {row.prediction}
                        </span>
                      </td>
                      <td className="px-2 py-2.5">
                        <RiskBadge risk={row.risk_level} />
                      </td>
                      <td className="pl-2 py-2.5 text-slate-300">{row.suggested_action}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
