import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { StrictMode } from 'react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { Camera } from '../components/Camera'
import { App } from '../App'
import { BackendProvider } from '../components/BackendContext'
import { api, ApiError } from '../api'
import { CLASS_NAMES, type Health, type ModelAvailability } from '../types'
import { experiment } from './fixtures'

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(done => { resolve = done })
  return { promise, resolve }
}

describe('camera lifecycle', () => {
  const stop = vi.fn()
  const stream = { getTracks: () => [{ stop }] } as unknown as MediaStream
  beforeEach(() => {
    stop.mockClear()
    Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: { getUserMedia: vi.fn().mockResolvedValue(stream) } })
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue()
    vi.spyOn(HTMLVideoElement.prototype, 'videoWidth', 'get').mockReturnValue(640)
    vi.spyOn(HTMLVideoElement.prototype, 'videoHeight', 'get').mockReturnValue(480)
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as unknown as CanvasRenderingContext2D)
  })
  async function ready() {
    await waitFor(() => expect(document.querySelector('video')?.srcObject).toBe(stream))
    fireEvent.loadedData(screen.getByLabelText('Live camera preview'))
  }
  it.each(['close', 'cancel', 'unmount'])('ignores delayed canvas callbacks after %s', async action => {
    let callback!: BlobCallback
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation(done => { callback = done })
    const onCapture = vi.fn(), onClose = vi.fn()
    const view = render(<Camera onCapture={onCapture} onClose={onClose} />)
    await ready()
    fireEvent.click(screen.getByRole('button', { name: 'Capture photo' }))
    if (action === 'close') fireEvent.click(screen.getByLabelText('Close camera'))
    else if (action === 'cancel') fireEvent(screen.getByRole('dialog'), new Event('cancel', { cancelable: true }))
    else view.unmount()
    await act(async () => callback(new Blob(['photo'], { type: 'image/jpeg' })))
    expect(onCapture).not.toHaveBeenCalled()
    expect(onClose).toHaveBeenCalledTimes(action === 'unmount' ? 0 : 1)
    expect(stop).toHaveBeenCalledTimes(1)
  })
  it('encodes and delivers only one photo for repeated capture actions', async () => {
    let callback!: BlobCallback
    const encode = vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation(done => { callback = done })
    const onCapture = vi.fn(), onClose = vi.fn()
    render(<Camera onCapture={onCapture} onClose={onClose} />)
    await ready()
    const button = screen.getByRole('button', { name: 'Capture photo' })
    fireEvent.click(button); fireEvent.click(button)
    expect(encode).toHaveBeenCalledTimes(1)
    expect(button).toBeDisabled()
    await act(async () => { callback(new Blob(['photo'], { type: 'image/jpeg' })); callback(new Blob(['late'], { type: 'image/jpeg' })) })
    expect(onCapture).toHaveBeenCalledTimes(1)
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(stop).toHaveBeenCalledTimes(1)
  })
  it.each(['close', 'unmount'])('stops a delayed permission result after %s', async action => {
    const permission = deferred<MediaStream>()
    vi.mocked(navigator.mediaDevices.getUserMedia).mockReturnValue(permission.promise)
    const onCapture = vi.fn(), onClose = vi.fn()
    const view = render(<Camera onCapture={onCapture} onClose={onClose} />)
    if (action === 'close') fireEvent.click(screen.getByLabelText('Close camera'))
    else view.unmount()
    await act(async () => permission.resolve(stream))
    expect(stop).toHaveBeenCalledTimes(1)
    expect(onCapture).not.toHaveBeenCalled()
  })
  it('does not attach a stale StrictMode permission result', async () => {
    const first = deferred<MediaStream>(), second = deferred<MediaStream>()
    const staleStop = vi.fn()
    vi.mocked(navigator.mediaDevices.getUserMedia).mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)
    render(<StrictMode><Camera onCapture={vi.fn()} onClose={vi.fn()} /></StrictMode>)
    await act(async () => first.resolve({ getTracks: () => [{ stop: staleStop }] } as unknown as MediaStream))
    expect(staleStop).toHaveBeenCalledTimes(1)
    await act(async () => second.resolve(stream))
    await ready()
    expect(document.querySelector('video')?.srcObject).toBe(stream)
  })
})

describe('backend connection states', () => {
  const models: ModelAvailability[] = [
    { model_id: 'mobilenet_v2', default: true, available: true, metrics_available: true, model_error: null, metrics_error: null },
    { model_id: 'custom_cnn', default: false, available: true, metrics_available: true, model_error: null, metrics_error: null },
  { model_id: 'resnet50', default: false, available: true, metrics_available: true, model_error: null, metrics_error: null },
  ]
  const healthy: Health = { status: 'ok', ready: true, inference_ready: true, metrics_ready: true, default_model: 'mobilenet_v2', models }
  function page() { render(<MemoryRouter><BackendProvider><App /></BackendProvider></MemoryRouter>) }
  beforeEach(() => {
    localStorage.clear()
    vi.spyOn(api, 'health').mockResolvedValue(healthy)
    vi.spyOn(api, 'models').mockResolvedValue({ default_model: 'mobilenet_v2', models })
    vi.spyOn(api, 'classes').mockResolvedValue({ classes: CLASS_NAMES.map((name, index) => ({ class_name: name, class_index: index, sorting_recommendation: '' })), disclaimer: '' })
    vi.spyOn(api, 'experiments').mockResolvedValue({ status: 'ok', models: { custom_cnn: experiment('custom_cnn'), mobilenet_v2: experiment('mobilenet_v2'), resnet50: experiment('resnet50') }, unavailable_models: [], errors: {}, benchmark: {} })
  })
  it('moves from connecting to connected only after readiness checks complete', async () => {
    const health = deferred<Health>()
    vi.mocked(api.health).mockReturnValue(health.promise)
    page()
    expect(screen.getByLabelText('Backend connection status')).toHaveTextContent('Connecting')
    await act(async () => health.resolve(healthy))
    expect(await screen.findByText('API connected')).toBeInTheDocument()
  })
  it('labels partial model availability degraded, preserving explicit selection', async () => {
    vi.mocked(api.health).mockResolvedValue({ ...healthy, status: 'degraded', ready: false, inference_ready: false })
    vi.mocked(api.models).mockResolvedValue({ default_model: 'mobilenet_v2', models: models.map(model => ({ ...model, available: model.model_id === 'custom_cnn' })) })
    page()
    expect(await screen.findByText('API degraded')).toBeInTheDocument()
    expect(screen.getByText(/MobileNetV2 is unavailable/)).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: /MobileNetV2/ })).toBeChecked()
    expect(screen.getByRole('radio', { name: /MobileNetV2/ })).toBeDisabled()
    expect(screen.getByRole('radio', { name: /Custom CNN/ })).toBeEnabled()
    expect(screen.queryByText('API disconnected')).not.toBeInTheDocument()
  })
  it('reports missing experiments and evaluation metrics while the API remains reachable', async () => {
    vi.mocked(api.models).mockResolvedValue({ default_model: 'mobilenet_v2', models: models.map(model => ({ ...model, metrics_available: false })) })
    vi.mocked(api.experiments).mockRejectedValue(new ApiError(503, 'Unavailable'))
    page()
    expect(await screen.findByText('API degraded')).toBeInTheDocument()
    expect(screen.getByText(/Evaluation metrics for MobileNetV2 are unavailable/)).toHaveTextContent('Experiment histories are unavailable.')
    expect(screen.getByRole('radio', { name: /MobileNetV2/ })).toBeEnabled()
  })
  it('reports disconnected only when all checks fail without an HTTP response', async () => {
    for (const method of [api.health, api.models, api.classes, api.experiments]) vi.mocked(method).mockRejectedValue(new ApiError(0, 'Offline'))
    page()
    expect(await screen.findByText('API disconnected')).toBeInTheDocument()
    expect(screen.getByText(/Backend unavailable. Start/)).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: /Custom CNN/ })).toBeDisabled()
  })
  it('explains a legacy evaluation configuration without changing the default', async () => {
    vi.mocked(api.health).mockResolvedValue({ ...healthy, ready: false, status: 'degraded', metrics_ready: false,
      evaluation_mode: 'legacy_two_model', evaluation_warning: 'Legacy two-model evaluation configured; ResNet50 results are unavailable.' })
    vi.mocked(api.models).mockResolvedValue({ default_model: 'mobilenet_v2', models: models.map(model => ({ ...model, metrics_available: model.model_id !== 'resnet50' })) })
    vi.mocked(api.experiments).mockResolvedValue({ status: 'degraded', models: { custom_cnn: experiment('custom_cnn'), mobilenet_v2: experiment('mobilenet_v2') }, unavailable_models: ['resnet50'], errors: { resnet50: 'Unavailable' }, benchmark: {} })
    page()
    expect(await screen.findByText('API degraded')).toBeInTheDocument()
    expect(screen.getByText(/Legacy two-model evaluation configured/)).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: /MobileNetV2/ })).toBeChecked()
    expect(screen.getByRole('radio', { name: /ResNet50/ })).toBeEnabled()
  })
  it('treats HTTP service errors as degraded rather than disconnected', async () => {
    for (const method of [api.health, api.models, api.classes, api.experiments]) vi.mocked(method).mockRejectedValue(new ApiError(503, 'Service unavailable'))
    page()
    expect(await screen.findByText('API degraded')).toBeInTheDocument()
    expect(screen.queryByText('API disconnected')).not.toBeInTheDocument()
  })
})
