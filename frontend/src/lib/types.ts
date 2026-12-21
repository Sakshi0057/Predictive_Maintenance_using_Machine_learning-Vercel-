export type RiskLevel = "Low" | "Moderate" | "High" | "Critical";

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  selected_model: string;
  decision_threshold: number;
  dataset_records: number;
}

export interface DatasetInfo {
  name: string;
  source: string;
  total_records: number;
  original_columns: number;
  input_features_count: number;
  normal_machines: number;
  failed_machines: number;
  failure_percentage: number;
  normal_percentage: number;
  missing_values: number;
  duplicate_rows: number;
  is_synthetic: boolean;
}

export interface TargetDistributionItem {
  label: string;
  value: number;
  count: number;
  percentage: number;
}

export interface FailureByTypeItem {
  type: "L" | "M" | "H";
  total: number;
  normal: number;
  failures: number;
  share_percentage: number;
  failure_rate_percentage: number;
}

export interface FailureModeItem {
  mode: string;
  count: number;
  percentage_of_failures: number;
  description: string;
}

export interface FeatureSummaryItem {
  feature: string;
  mean: number;
  std: number;
  min: number;
  median: number;
  max: number;
  normal_mean: number;
  failure_mean: number;
}

export interface CorrelationMatrix {
  columns: string[];
  short_labels: string[];
  matrix: number[][];
}

export interface DashboardResponse {
  dataset_info: DatasetInfo;
  target_distribution: TargetDistributionItem[];
  failure_by_type: FailureByTypeItem[];
  failure_modes: FailureModeItem[];
  feature_summary: FeatureSummaryItem[];
  correlation_matrix: CorrelationMatrix;
  selected_model: string;
  decision_threshold: number;
  test_metrics_summary: Record<string, number>;
}

export interface SinglePredictionInput {
  type: "L" | "M" | "H";
  air_temperature: number;
  process_temperature: number;
  rotational_speed: number;
  torque: number;
  tool_wear: number;
}

export interface ShapContribution {
  feature: string;
  label: string;
  unit: string;
  value: string | number;
  shap_value: number;
  abs_shap: number;
  direction: "increases_risk" | "decreases_risk";
}

export interface SinglePredictionResponse {
  failure_probability: number;
  prediction: "Normal" | "Failure";
  prediction_code: number;
  threshold_used: number;
  selected_model: string;
  risk_level: RiskLevel;
  suggested_action: string;
  inputs: Record<string, string | number>;
  shap_base_value: number;
  shap_contributions: ShapContribution[];
}

export interface BulkRowPrediction {
  row_number: number;
  type: string;
  air_temperature: number;
  process_temperature: number;
  rotational_speed: number;
  torque: number;
  tool_wear: number;
  failure_probability: number;
  prediction: "Normal" | "Failure";
  prediction_code: number;
  risk_level: RiskLevel;
  suggested_action: string;
}

export interface BulkRowError {
  row_number: number;
  error: string;
}

export interface BulkPredictionResponse {
  total_rows_uploaded: number;
  valid_rows_count: number;
  invalid_rows_count: number;
  normal_predictions: number;
  failure_predictions: number;
  threshold_used: number;
  selected_model: string;
  results: BulkRowPrediction[];
  invalid_rows: BulkRowError[];
}

export interface MetricsBlock {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  f2_score: number;
  roc_auc: number;
  pr_auc: number;
}

export interface ModelComparisonRow {
  model: string;
  strategy: string;
  train_pr_auc: number;
  train_roc_auc: number;
  val_accuracy: number;
  val_precision: number;
  val_recall: number;
  val_f1_score: number;
  val_f2_score: number;
  val_roc_auc: number;
  val_pr_auc: number;
}

export interface ThresholdSweepPoint {
  threshold: number;
  precision: number;
  recall: number;
  f1_score: number;
  f2_score: number;
  meets_precision_constraint: boolean;
}

export interface ModelPerformanceResponse {
  selected_model: string;
  selection_criteria: string;
  selected_threshold: number;
  threshold_criteria: string;
  split_summary: {
    train: { rows: number; failures: number; percentage: number };
    validation: { rows: number; failures: number; percentage: number };
    test: { rows: number; failures: number; percentage: number };
    random_state: number;
  };
  train_metrics_at_threshold: MetricsBlock;
  validation_metrics_at_threshold: MetricsBlock;
  test_metrics: MetricsBlock;
  confusion_matrix: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
    matrix: number[][];
  };
  classification_report: Record<string, Record<string, number> | number>;
  model_comparison: ModelComparisonRow[];
  threshold_sweep: ThresholdSweepPoint[];
  roc_curve: { fpr: number; tpr: number; threshold: number }[];
  pr_curve: { recall: number; precision: number; threshold: number }[];
}

export interface GlobalImportanceItem {
  feature: string;
  label: string;
  unit: string;
  mean_abs_shap: number;
  importance_percentage: number;
  mean_signed_shap: number;
  impact_summary: string;
  high_risk_direction: string;
}

export interface SummaryPoint {
  feature: string;
  label: string;
  shap_value: number;
  feature_value: string | number;
  normalized_value: number;
}

export interface SampleCaseExplanation {
  case_title: string;
  actual_label: number;
  inputs: Record<string, string | number>;
  base_value: number;
  predicted_probability: number;
  contributions: ShapContribution[];
}

export interface ExplainabilityResponse {
  explainer_type: string;
  sample_size: number;
  base_value: number;
  global_importance: GlobalImportanceItem[];
  summary_points: SummaryPoint[];
  sample_cases: SampleCaseExplanation[];
  feature_guides: {
    feature: string;
    label: string;
    unit: string;
    impact_summary: string;
    high_risk_direction: string;
  }[];
}
