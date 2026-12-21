import type {
  BulkPredictionResponse,
  DashboardResponse,
  ExplainabilityResponse,
  HealthResponse,
  ModelPerformanceResponse,
  SinglePredictionInput,
  SinglePredictionResponse,
} from "./types";

const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "").replace(/\/+$/, "");

function buildUrl(path: string): string {
  return `${API_BASE}${path}`;
}

async function handleResponse<T>(res: Response): Promise<T> {
  const contentType = res.headers.get("content-type") || "";
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    if (contentType.includes("application/json")) {
      const payload = await res.json().catch(() => null);
      if (payload?.detail) {
        message = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
      }
    } else {
      const text = await res.text().catch(() => "");
      if (text) message = text;
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(buildUrl("/api/health"), { cache: "no-store" });
  return handleResponse<HealthResponse>(res);
}

export async function fetchDashboard(): Promise<DashboardResponse> {
  const res = await fetch(buildUrl("/api/dashboard"), { cache: "no-store" });
  return handleResponse<DashboardResponse>(res);
}

export async function predictSingle(input: SinglePredictionInput): Promise<SinglePredictionResponse> {
  const res = await fetch(buildUrl("/api/predict"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  return handleResponse<SinglePredictionResponse>(res);
}

export async function predictBulkCsv(file: File): Promise<BulkPredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(buildUrl("/api/predict/bulk"), {
    method: "POST",
    body: formData,
  });
  return handleResponse<BulkPredictionResponse>(res);
}

export async function fetchModelPerformance(): Promise<ModelPerformanceResponse> {
  const res = await fetch(buildUrl("/api/model-performance"), { cache: "no-store" });
  return handleResponse<ModelPerformanceResponse>(res);
}

export async function fetchExplainability(): Promise<ExplainabilityResponse> {
  const res = await fetch(buildUrl("/api/explainability"), { cache: "no-store" });
  return handleResponse<ExplainabilityResponse>(res);
}
