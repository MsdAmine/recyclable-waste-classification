import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { App } from '../App'
import { api, ApiError } from '../api'
import { BackendProvider } from '../components/BackendContext'
import { percent, validateImageFile } from '../format'
import { CLASS_NAMES, type ModelAvailability, type Prediction } from '../types'
import { experiment, metrics, prediction } from './fixtures'

const availability: ModelAvailability[] = [
  { model_id: 'mobilenet_v2', default: true, available: true, metrics_available: true, model_error: null, metrics_error: null },
  { model_id: 'custom_cnn', default: false, available: true, metrics_available: true, model_error: null, metrics_error: null },
  { model_id: 'resnet50', default: false, available: true, metrics_available: true, model_error: null, metrics_error: null },
]
function page(path = '/') {
  return render(<MemoryRouter initialEntries={[path]}><BackendProvider><App /></BackendProvider></MemoryRouter>)
}
function choose(file = new File(['synthetic PNG'], 'item.png', { type: 'image/png' })) {
  fireEvent.change(screen.getByLabelText('Upload waste image'), { target: { files: [file] } })
}
beforeEach(() => {
  localStorage.clear()
  vi.spyOn(api, 'health').mockResolvedValue({ status: 'ok', ready: true, inference_ready: true, metrics_ready: true, default_model: 'mobilenet_v2', models: availability })
  vi.spyOn(api, 'models').mockResolvedValue({ default_model: 'mobilenet_v2', models: availability })
  vi.spyOn(api, 'classes').mockResolvedValue({ classes: CLASS_NAMES.map((name, index) => ({ class_name: name, class_index: index, sorting_recommendation: 'Follow local rules.' })), disclaimer: 'Local rules vary.' })
  vi.spyOn(api, 'predict').mockResolvedValue(prediction())
  vi.spyOn(api, 'metrics').mockResolvedValue({ status: 'ok', models: { custom_cnn: metrics(.7), mobilenet_v2: metrics(.8), resnet50: metrics(.9) }, unavailable_models: [] })
  vi.spyOn(api, 'modelMetrics').mockImplementation(async id => ({ model_id: id, metrics: metrics(id === 'resnet50' ? .9 : id === 'custom_cnn' ? .7 : .8) }))
  vi.spyOn(api, 'experiments').mockResolvedValue({ status: 'ok', models: { custom_cnn: experiment('custom_cnn'), mobilenet_v2: experiment('mobilenet_v2'), resnet50: experiment('resnet50') }, errors: {}, unavailable_models: [], benchmark: { batch_size: 1, warmup_iterations: 5, repeats: 30 } })
})

describe('upload validation and probability formatting', () => {
  it('accepts JPEG and PNG, rejects empty, wrong-format and oversized files', () => {
    expect(validateImageFile(new File(['a'], 'a.png', { type: 'image/png' }))).toBeNull()
    expect(validateImageFile(new File(['a'], 'a.jpg', { type: 'image/jpeg' }))).toBeNull()
    expect(validateImageFile(new File([], 'a.png', { type: 'image/png' }))).toMatch(/empty/)
    expect(validateImageFile(new File(['a'], 'a.gif', { type: 'image/gif' }))).toMatch(/JPEG or PNG/)
    expect(validateImageFile(new File([new Uint8Array(5 * 1024 ** 2 + 1)], 'a.png', { type: 'image/png' }))).toMatch(/5 MiB/)
  })
  it('formats probabilities as percentages without confusing fractions and percent', () => {
    expect(percent(.8469657)).toBe('84.7%')
    expect(percent(0)).toBe('0.0%')
    expect(percent(1)).toBe('100.0%')
  })
})

describe('classifier', () => {
  it('requires an explicit submission and shows success with all six probabilities', async () => {
    const user = userEvent.setup()
    page()
    expect(screen.getByRole('button', { name: 'Classify image' })).toBeDisabled()
    await screen.findByText('API connected')
    choose()
    expect(api.predict).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Classify image' }))
    expect(await screen.findByText('This looks like')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Plastic' })).toBeInTheDocument()
    expect(screen.getAllByRole('meter')).toHaveLength(6)
    expect(screen.getByText('12.3 ms')).toBeInTheDocument()
    expect(screen.getByText(/not guaranteed correctness/)).toBeInTheDocument()
    expect(api.predict).toHaveBeenCalledWith(expect.any(File), 'mobilenet_v2', expect.any(AbortSignal))
  })
  it('honors explicit model selection and comparison', async () => {
    const user = userEvent.setup()
    page(); await screen.findByText('API connected'); choose()
    await user.click(screen.getByRole('radio', { name: /Custom CNN/ }))
    vi.mocked(api.predict).mockResolvedValueOnce(prediction('custom_cnn'))
    await user.click(screen.getByRole('button', { name: 'Classify image' }))
    await screen.findByText('Classified with Custom CNN')
    expect(api.predict).toHaveBeenLastCalledWith(expect.any(File), 'custom_cnn', expect.any(AbortSignal))
    await user.click(screen.getByRole('button', { name: 'Compare with MobileNetV2' }))
    expect(await screen.findByText('Classified with MobileNetV2')).toBeInTheDocument()
  })
  it('classifies the same image with all three models sequentially', async () => {
    const user = userEvent.setup()
    const image = new File(['synthetic PNG'], 'same-item.png', { type: 'image/png' })
    page(); await screen.findByText('API connected'); choose(image)
    expect(screen.getAllByRole('radio')).toHaveLength(3)
    expect(screen.getByRole('radio', { name: /MobileNetV2/ })).toBeChecked()
    expect(screen.getByText('Highest measured classification accuracy')).toBeInTheDocument()
    await user.click(screen.getByRole('radio', { name: /ResNet50/ }))
    vi.mocked(api.predict).mockImplementation(async (_image, id) => prediction(id))
    await user.click(screen.getByRole('button', { name: 'Classify image' }))
    await screen.findByText('Classified with ResNet50')
    await user.dblClick(screen.getByRole('button', { name: 'Compare with Custom CNN' }))
    await screen.findByText('Classified with Custom CNN')
    await user.click(screen.getByRole('button', { name: 'Compare with MobileNetV2' }))
    await screen.findByText('Classified with MobileNetV2')
    expect(vi.mocked(api.predict).mock.calls.map(call => call[1])).toEqual(['resnet50', 'custom_cnn', 'mobilenet_v2'])
    expect(vi.mocked(api.predict).mock.calls.every(call => call[0] === image)).toBe(true)
  })
  it('keeps the default and degrades only ResNet50 when it is unavailable', async () => {
    vi.mocked(api.models).mockResolvedValue({ default_model: 'mobilenet_v2', models: availability.map(item => ({ ...item, available: item.model_id !== 'resnet50' })) })
    page(); await screen.findByText('API degraded'); choose()
    expect(screen.getByRole('radio', { name: /ResNet50/ })).toBeDisabled()
    expect(screen.getByRole('radio', { name: /MobileNetV2/ })).toBeChecked()
    expect(screen.getByRole('button', { name: 'Classify image' })).toBeEnabled()
    expect(screen.getByText(/ResNet50 is unavailable/)).toBeInTheDocument()
  })
  it('never falls back when MobileNetV2 is unavailable', async () => {
    vi.mocked(api.models).mockResolvedValue({ default_model: 'mobilenet_v2', models: availability.map(item => ({ ...item, available: item.model_id === 'custom_cnn' })) })
    page(); await screen.findByText('API degraded'); choose()
    await waitFor(() => expect(screen.getByRole('radio', { name: /MobileNetV2/ })).toBeDisabled())
    expect(screen.getByRole('radio', { name: /MobileNetV2/ })).toBeChecked()
    expect(screen.getByRole('button', { name: 'Classify image' })).toBeDisabled()
    expect(api.predict).not.toHaveBeenCalled()
  })
  it('renders errors and allows a deliberate retry', async () => {
    vi.mocked(api.predict).mockRejectedValueOnce(new ApiError(429, 'The classifier is busy. Wait a moment, then try again.'))
    const user = userEvent.setup()
    page(); await screen.findByText('API connected'); choose()
    await user.click(screen.getByRole('button', { name: 'Classify image' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('classifier is busy')
    expect(screen.getByRole('button', { name: 'Classify image' })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: 'Classify image' }))
    expect(await screen.findByText('This looks like')).toBeInTheDocument()
  })
  it('blocks duplicates and ignores a response after the image is removed', async () => {
    let resolve!: (result: Prediction) => void
    vi.mocked(api.predict).mockImplementationOnce(() => new Promise(done => { resolve = done }))
    const user = userEvent.setup()
    page(); await screen.findByText('API connected'); choose()
    await user.dblClick(screen.getByRole('button', { name: 'Classify image' }))
    expect(api.predict).toHaveBeenCalledTimes(1)
    expect(screen.getByText('Classifying image…')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Remove' }))
    await act(async () => resolve(prediction()))
    expect(screen.queryByText('This looks like')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Classify image' })).toBeDisabled()
  })
  it('reports an invalid file and backend failure without fake predictions', async () => {
    vi.mocked(api.health).mockRejectedValue(new ApiError(0, 'Unavailable'))
    vi.mocked(api.models).mockRejectedValue(new ApiError(0, 'Unavailable'))
    vi.mocked(api.classes).mockRejectedValue(new ApiError(0, 'Unavailable'))
    vi.mocked(api.experiments).mockRejectedValue(new ApiError(0, 'Unavailable'))
    page()
    expect(await screen.findByText(/Backend unavailable. Start/)).toBeInTheDocument()
    choose(new File(['gif'], 'wrong.gif', { type: 'image/gif' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('JPEG or PNG')
    expect(api.predict).not.toHaveBeenCalled()
  })
  it('handles camera denial and stops camera tracks on close', async () => {
    const user = userEvent.setup()
    const stop = vi.fn()
    const getUserMedia = vi.fn().mockRejectedValueOnce(new Error('Denied')).mockResolvedValue({ getTracks: () => [{ stop }] })
    Object.defineProperty(navigator, 'mediaDevices', { value: { getUserMedia }, configurable: true })
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue()
    page(); await screen.findByText('API connected')
    await user.click(screen.getByRole('button', { name: 'Use camera' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('permission was denied')
    await user.click(screen.getByLabelText('Close camera'))
    await user.click(screen.getByRole('button', { name: 'Use camera' }))
    await waitFor(() => expect(getUserMedia).toHaveBeenCalledTimes(2))
    await user.click(screen.getByLabelText('Close camera'))
    expect(stop).toHaveBeenCalledTimes(1)
  })
})

describe('insights and navigation', () => {
  it('renders all three models and the independent ResNet50 fine-tuning boundary', async () => {
    const user = userEvent.setup()
    page('/insights')
    await act(async () => { await vi.dynamicImportSettled() })
    expect((await screen.findAllByText('90.0%')).length).toBeGreaterThan(0)
    expect(screen.getByRole('columnheader', { name: 'ResNet50' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'ResNet50' }))
    expect(await screen.findByText('ResNet50 · raw confusion matrix')).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'ResNet50 training and validation accuracy' })).toBeInTheDocument()
    expect(screen.getByText(/Feature extraction ends after epoch 2/)).toHaveTextContent('Fine-tuning begins at epoch 3')
    expect(screen.getAllByText('16').length).toBeGreaterThan(0)
    expect(screen.getByText(/Checkpoint size is disk storage, not runtime RAM/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'ResNet50' }).querySelector('.model-swatch')).toHaveStyle({ background: 'var(--chart-tertiary)' })
  })
  it('isolates unavailable ResNet50 metrics and history from the other models', async () => {
    vi.mocked(api.metrics).mockResolvedValue({ status: 'degraded', models: { custom_cnn: metrics(.7), mobilenet_v2: metrics(.8) }, unavailable_models: ['resnet50'] })
    vi.mocked(api.experiments).mockResolvedValue({ status: 'degraded', models: { custom_cnn: experiment('custom_cnn'), mobilenet_v2: experiment('mobilenet_v2') }, unavailable_models: ['resnet50'], errors: { resnet50: 'Unavailable' }, benchmark: {} })
    vi.mocked(api.modelMetrics).mockImplementation(async id => {
      if (id === 'resnet50') throw new ApiError(503, 'Unavailable')
      return { model_id: id, metrics: metrics(.8) }
    })
    const user = userEvent.setup()
    page('/insights')
    await screen.findByText(/Some model metrics are unavailable/)
    await user.click(screen.getByRole('button', { name: 'ResNet50' }))
    expect(await screen.findByText('Detailed metrics for ResNet50 are unavailable.')).toBeInTheDocument()
    expect(screen.getByText(/Training history for ResNet50 is unavailable/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Custom CNN' }))
    expect(await screen.findByText('Custom CNN · raw confusion matrix')).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'Custom CNN training and validation accuracy' })).toBeInTheDocument()
  })
  it('renders actual mocked API metrics, matrices and stage transition', async () => {
    const user = userEvent.setup()
    page('/insights')
    await act(async () => { await vi.dynamicImportSettled() })
    expect((await screen.findAllByText('80.0%', {}, { timeout: 5000 })).length).toBeGreaterThan(0)
    expect(screen.getByText('Where predictions land')).toBeInTheDocument()
    expect(await screen.findByText(/Feature extraction ends after epoch 1/)).toBeInTheDocument()
    expect(screen.getByText(/Fine-tuning begins at epoch 2/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Row-normalized' }))
    expect(screen.getByText('MobileNetV2 · row-normalized confusion matrix')).toBeInTheDocument()
    expect(screen.getAllByText('100.0%')).toHaveLength(6)
    expect(screen.getAllByText('1,200').length).toBeGreaterThan(0)
  })
  it('shows artifact errors instead of invented metric values', async () => {
    vi.mocked(api.metrics).mockRejectedValue(new ApiError(503, 'Unavailable'))
    vi.mocked(api.experiments).mockRejectedValue(new ApiError(503, 'Unavailable'))
    vi.mocked(api.modelMetrics).mockRejectedValue(new ApiError(503, 'Unavailable'))
    page('/insights')
    expect(await screen.findByText(/Evaluation metrics are unavailable/)).toBeInTheDocument()
    expect(screen.queryByText('80.0%')).not.toBeInTheDocument()
    expect(screen.getByText(/No curves or experiment values are estimated/)).toBeInTheDocument()
  })
  it('persists theme and navigates to project information', async () => {
    const user = userEvent.setup()
    page(); await screen.findByText('API connected')
    await user.click(screen.getByLabelText('Switch to dark theme'))
    expect(localStorage.getItem('ecosort-theme')).toBe('dark')
    expect(document.documentElement.dataset.theme).toBe('dark')
    await user.click(screen.getByRole('link', { name: 'About' }))
    expect(await screen.findByRole('heading', { name: /A practical question/ })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Explore the repository/ })).toHaveAttribute('href', 'https://github.com/MsdAmine/recyclable-waste-classification')
  })
})
