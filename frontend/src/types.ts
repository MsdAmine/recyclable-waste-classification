export const CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash'] as const
export type ClassName = typeof CLASS_NAMES[number]
export const MODEL_IDS = ['custom_cnn', 'mobilenet_v2', 'resnet50'] as const
export type ModelId = typeof MODEL_IDS[number]
export const MODEL_LABELS: Record<ModelId, string> = { custom_cnn: 'Custom CNN', mobilenet_v2: 'MobileNetV2', resnet50: 'ResNet50' }
export const MODEL_DESCRIPTIONS: Record<ModelId, string> = {
  custom_cnn: 'Fastest measured inference', mobilenet_v2: 'Balanced performance and computational cost', resnet50: 'Highest measured classification accuracy',
}
export const MODEL_COLORS: Record<ModelId, string> = { custom_cnn: 'var(--chart-secondary)', mobilenet_v2: 'var(--chart-primary)', resnet50: 'var(--chart-tertiary)' }
export interface ModelAvailability { model_id: ModelId; default: boolean; available: boolean; metrics_available: boolean; model_error: string | null; metrics_error: string | null; experiments_available?: boolean; experiment_error?: string | null }
export interface Health { status: 'ok' | 'degraded'; ready: boolean; inference_ready: boolean; metrics_ready: boolean; default_model: ModelId; models: ModelAvailability[]; evaluation_mode?: string; evaluation_warning?: string | null }
export interface ClassInfo { class_name: ClassName; class_index: number; sorting_recommendation: string }
export interface Prediction { model_id: ModelId; predicted_class: ClassName; class_index: number; confidence: number; probabilities: Record<ClassName, number>; sorting_recommendation: string; disclaimer: string; inference_duration_ms: number }
export interface PerClass { precision: number; recall: number; 'f1-score': number; support: number }
export interface Metrics {
  sample_count: number; accuracy: number; macro_precision: number; macro_recall: number; macro_f1: number;
  weighted_precision: number; weighted_recall: number; weighted_f1: number; sparse_categorical_crossentropy: number;
  per_class: Record<ClassName, PerClass>; confusion_matrix: number[][]; normalized_confusion_matrix: number[][];
  latency: { mean_ms: number; median_ms: number; p95_ms: number }
}
export interface MetricsResponse { status: string; models: Partial<Record<ModelId, Metrics>>; unavailable_models: ModelId[] }
export interface HistoryPoint { epoch: number; stage: string; stage_epoch: number; accuracy: number; val_accuracy: number; loss: number; val_loss: number; learning_rate: number }
export interface Experiment {
  model_id: ModelId; parameters: number; checkpoint_size_bytes: number; training_duration_seconds: number;
  training_batch_size: number;
  training_samples: number; validation_samples: number; selected_stage: string; best_epoch: number;
  validation_accuracy: number; validation_loss: number; fine_tuning_start_epoch: number | null;
  stages: { stage: string; epochs_completed: number; best_epoch: number; trainable_parameters: number | null }[]; history: HistoryPoint[];
}
export interface ExperimentsResponse {
  status: string; models: Partial<Record<ModelId, Experiment>>; unavailable_models: ModelId[]; errors: Partial<Record<ModelId, string>>;
  benchmark: { device?: string; batch_size?: number; warmup_iterations?: number; repeats?: number; timing?: string; processor?: string; logical_cpus?: number }
}
