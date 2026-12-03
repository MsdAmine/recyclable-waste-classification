import { CLASS_NAMES, type ClassInfo, type ExperimentsResponse, type Health, type Metrics, type MetricsResponse, type ModelAvailability, type ModelId, type Prediction } from './types'

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
const MESSAGES: Record<number, string> = {
  400: 'This image or model selection could not be processed. Choose another image.',
  413: 'This image exceeds a size limit. Choose a JPEG or PNG under 5 MiB and 20 million pixels.',
  415: 'Choose a valid JPEG or PNG image.',
  422: 'The image upload is incomplete. Choose an image and try again.',
  429: 'The classifier is busy. Wait a moment, then try again.',
  503: 'The requested model or artifact is unavailable. Check the backend and try again.',
}
export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message) }
}
async function request<T>(path: string, options: RequestInit = {}, allowDegraded = false): Promise<T> {
  let response: Response
  try { response = await fetch(`${API_BASE_URL}${path}`, options) }
  catch (error) {
    if (error instanceof Error && error.name === 'AbortError') throw error
    throw new ApiError(0, 'Cannot reach the local backend. Start the API, then retry.')
  }
  if (!response.ok && !(allowDegraded && response.status === 503)) {
    throw new ApiError(response.status, MESSAGES[response.status] || 'The request could not be completed. Please retry.')
  }
  try { return await response.json() as T }
  catch { throw new ApiError(response.status, 'The backend returned an unreadable response.') }
}
export const api = {
  health: (signal?: AbortSignal) => request<Health>('/api/health', { signal }, true),
  models: (signal?: AbortSignal) => request<{ default_model: ModelId; models: ModelAvailability[] }>('/api/models', { signal }),
  classes: (signal?: AbortSignal) => request<{ classes: ClassInfo[]; disclaimer: string }>('/api/classes', { signal }),
  metrics: (signal?: AbortSignal) => request<MetricsResponse>('/api/metrics', { signal }),
  modelMetrics: (model: ModelId, signal?: AbortSignal) => request<{ model_id: ModelId; metrics: Metrics }>(`/api/metrics/${model}`, { signal }),
  experiments: (signal?: AbortSignal) => request<ExperimentsResponse>('/api/experiments', { signal }),
  async predict(image: File, model: ModelId, signal?: AbortSignal): Promise<Prediction> {
    const body = new FormData()
    body.append('image', image)
    body.append('model_id', model)
    const result = await request<Prediction>('/api/predict', { method: 'POST', body, signal })
    const values = CLASS_NAMES.map(name => result.probabilities?.[name])
    if (result.model_id !== model || !Number.isInteger(result.class_index) || result.class_index < 0 || result.class_index > 5
      || CLASS_NAMES[result.class_index] !== result.predicted_class
      || values.some(value => !Number.isFinite(value) || value < 0 || value > 1)
      || Math.abs(values.reduce((sum, value) => sum + value, 0) - 1) > .0001
      || !Number.isFinite(result.confidence) || Math.abs(Math.max(...values) - result.confidence) > .0001
      || Math.abs(values[result.class_index] - result.confidence) > .0001
      || !Number.isFinite(result.inference_duration_ms) || result.inference_duration_ms < 0) {
      throw new ApiError(502, 'The backend returned an invalid prediction.')
    }
    return result
  },
}
