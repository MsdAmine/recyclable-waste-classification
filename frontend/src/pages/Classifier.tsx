import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import { Camera as CameraIcon, Check, Clock3, ImagePlus, Leaf, LoaderCircle, RefreshCw, ScanLine, ShieldCheck, Sparkles, Trash2, Upload, X } from 'lucide-react'
import { api } from '../api'
import { useBackend } from '../components/backend-state'
import { Camera } from '../components/Camera'
import { CLASS_NAMES, MODEL_LABELS, type ModelId, type Prediction } from '../types'
import { milliseconds, percent, titleCase, validateImageFile } from '../format'

export function Classifier() {
  const backend = useBackend()
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [model, setModel] = useState<ModelId>('mobilenet_v2')
  const [result, setResult] = useState<Prediction | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const [camera, setCamera] = useState(false)
  const picker = useRef<HTMLInputElement>(null)
  const generation = useRef(0)
  const inFlight = useRef(false)
  const controller = useRef<AbortController | null>(null)
  const available = backend.models.some(item => item.model_id === model && item.available)
  useEffect(() => {
    if (!file) { setPreview(''); return }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])
  useEffect(() => () => { generation.current++; controller.current?.abort() }, [])
  function invalidate() {
    generation.current++
    controller.current?.abort()
    inFlight.current = false
    setBusy(false)
    setResult(null)
    setError('')
  }
  function chooseFile(next: File) {
    invalidate()
    const message = validateImageFile(next)
    setFile(message ? null : next)
    setError(message || '')
  }
  function picked(event: ChangeEvent<HTMLInputElement>) {
    const next = event.target.files?.[0]
    if (next) chooseFile(next)
    event.target.value = ''
  }
  function drop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setDragging(false)
    if (event.dataTransfer.files.length !== 1) { invalidate(); setError('Choose one image at a time.'); return }
    chooseFile(event.dataTransfer.files[0])
  }
  async function submit(selected = model) {
    if (!file || inFlight.current || !backend.models.some(item => item.model_id === selected && item.available)) return
    const request = ++generation.current
    controller.current?.abort()
    const abort = new AbortController()
    controller.current = abort
    inFlight.current = true
    setBusy(true); setResult(null); setError(''); setModel(selected)
    try {
      const prediction = await api.predict(file, selected, abort.signal)
      if (request === generation.current && !abort.signal.aborted) setResult(prediction)
    } catch (failure) {
      if (request === generation.current && !abort.signal.aborted) setError(failure instanceof Error ? failure.message : 'Classification failed. Please retry.')
    } finally {
      if (request === generation.current) { inFlight.current = false; setBusy(false) }
    }
  }
  const other: ModelId = result?.model_id === 'mobilenet_v2' ? 'custom_cnn' : 'mobilenet_v2'
  return <>
    <section className="hero classifier-hero">
      <div><p className="eyebrow"><span className="tiny-leaf"><Leaf size={14} /></span> SMALL ACTIONS. INFORMED CHOICES.</p>
        <h1>Know your waste.<br /><span>Choose what’s next.</span></h1>
        <p className="hero-copy">A photo. A little intelligence. A clearer starting point for sorting everyday waste.</p>
      </div>
      <div className="hero-note"><span className="line-icon"><ScanLine size={24} /></span><div><strong>One item. Six possibilities.</strong><p>Built with deep learning.<br />Designed for thoughtful decisions.</p></div></div>
    </section>
    {(backend.error || (!backend.loading && !backend.health?.ready)) && <div className="notice connection-notice" role="status"><span>{backend.error || 'The backend is partially ready. Available models can still classify; some artifacts may be missing.'}</span><button className="text-button" onClick={backend.refresh}><RefreshCw size={15} /> Retry connection</button></div>}
    <div className="classifier-grid">
      <section className="panel workspace" aria-labelledby="upload-title">
        <div className="card-heading"><div><p className="eyebrow">YOUR IMAGE</p><h2 id="upload-title">Let’s take a closer look.</h2></div><span className="quiet-tag">Private by design</span></div>
        <input ref={picker} id="image-upload" className="sr-only" type="file" accept="image/jpeg,image/png" onChange={picked} aria-label="Upload waste image" tabIndex={-1} />
        <div className={`dropzone ${dragging ? 'dragging' : ''} ${preview ? 'has-preview' : ''}`} onDragOver={event => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={drop}>
          {preview ? <>
            <img src={preview} className="image-preview" alt="Selected waste item" onError={() => { invalidate(); setFile(null); setError('This image could not be displayed. Choose a valid JPEG or PNG.') }} />
            <div className="preview-actions"><button className="button surface" onClick={() => picker.current?.click()}><RefreshCw size={16} /> Replace</button><button className="button surface" onClick={() => { invalidate(); setFile(null) }}><X size={16} /> Remove</button></div>
          </> : <div className="upload-empty"><span className="upload-icon"><ImagePlus size={32} strokeWidth={1.5} /></span><h3>Make room for a better decision.</h3><p>Drop your image here, or choose a photo to begin.</p><button className="button primary" onClick={() => picker.current?.click()}><Upload size={17} /> Choose an image</button><span className="file-hint">JPEG or PNG · up to 5 MiB</span></div>}
        </div>
        <div className="upload-toolbar"><span>{file ? <><Check size={15} /> <span className="filename">{file.name}</span></> : <><ShieldCheck size={16} /> Images are never stored</>}</span><button className="text-button" onClick={() => setCamera(true)}><CameraIcon size={17} /> Use camera</button></div>
        <fieldset className="model-fieldset"><legend>Choose a model</legend><div className="model-options">
          {(['mobilenet_v2', 'custom_cnn'] as ModelId[]).map(id => {
            const item = backend.models.find(entry => entry.model_id === id)
            return <label key={id} className={`model-option ${model === id ? 'selected' : ''} ${!item?.available ? 'unavailable' : ''}`}><input type="radio" name="model" value={id} checked={model === id} disabled={!item?.available} onChange={() => { invalidate(); setModel(id) }} /><span><strong>{MODEL_LABELS[id]}{id === 'mobilenet_v2' && <span className="preferred-tag">Preferred</span>}</strong><small>{backend.loading ? 'Checking availability…' : !item?.available ? 'Currently unavailable' : id === 'mobilenet_v2' ? 'ImageNet transfer learning' : 'Compact baseline network'}</small></span></label>
          })}
        </div><p className="fine-print">Preferred model selected from validation performance. No automatic fallback.</p></fieldset>
        {error && <div className="notice error" role="alert">{error}</div>}
        <button className="button primary full classify-button" disabled={!file || !available || busy} onClick={() => void submit()}>{busy ? <><LoaderCircle className="spin" size={19} /> Classifying image…</> : <><Sparkles size={18} /> Classify image</>}</button>
      </section>
      <aside className="panel result-panel" aria-label="Classification result" aria-live="polite" aria-busy={busy}>
        <div className="card-heading"><p className="eyebrow">THE BIGGER PICTURE</p>{result && <span className="quiet-tag"><Check size={13} /> Complete</span>}</div>
        {busy ? <div className="result-empty"><span className="result-emblem"><LoaderCircle className="spin" size={34} /></span><h2>A moment of clarity<br />is on its way.</h2><p>Looking at your image with {MODEL_LABELS[model]}.</p><button className="text-button" onClick={invalidate}>Cancel classification</button></div> : result ? <div className="prediction-result">
          <p className="result-label">This looks like</p><h2 className="result-category">{titleCase(result.predicted_class)}</h2>
          <div className="result-stats"><div><strong>{percent(result.confidence)}</strong><span>Softmax confidence</span></div><div><strong><Clock3 size={17} />{milliseconds(result.inference_duration_ms)}</strong><span>Model inference</span></div></div>
          <div className="probabilities"><h3>All six possibilities</h3>{CLASS_NAMES.map(name => <div className={`probability ${name === result.predicted_class ? 'winner' : ''}`} key={name}><div><span>{titleCase(name)}</span><strong>{percent(result.probabilities[name])}</strong></div><div className="probability-track" role="meter" aria-label={`${titleCase(name)} probability`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Number((result.probabilities[name] * 100).toFixed(1))}><span style={{ width: `${result.probabilities[name] * 100}%` }} /></div></div>)}</div>
          <div className="recommendation"><Leaf size={20} /><div><h3>A thoughtful next step</h3><p>{result.sorting_recommendation}</p></div></div>
          <p className="fine-print">{result.disclaimer} Confidence is the maximum Softmax probability, not guaranteed correctness.</p>
          <p className="model-credit">Classified with {MODEL_LABELS[result.model_id]}</p>
          {backend.models.some(item => item.model_id === other && item.available) && <button className="button secondary full" onClick={() => void submit(other)}><RefreshCw size={16} /> Compare with {MODEL_LABELS[other]}</button>}
        </div> : <div className="result-empty"><span className="result-emblem"><Leaf size={35} strokeWidth={1.3} /></span><h2>Clarity starts<br />with one image.</h2><p>Your classification, class probabilities and sorting guidance will appear here.</p><div className="category-chips">{CLASS_NAMES.map(name => <span key={name}>{titleCase(name)}</span>)}</div></div>}
        {!result && !busy && <div className="result-bottom"><Trash2 size={18} /><p>Sorting rules vary by location.<br />Always check your local guidance.</p></div>}
      </aside>
    </div>
    <section className="tips-grid" aria-label="Better photo tips"><div><ScanLine size={22} /><h3>Keep it simple</h3><p>One item, a clear background and good light help the model see what matters.</p></div><div><ShieldCheck size={22} /><h3>Your image stays yours</h3><p>Processed by your local backend, held in memory and never saved to storage.</p></div><div><Leaf size={22} /><h3>A guide, not a guarantee</h3><p>Use predictions as a starting point. Material, contamination and local rules all matter.</p></div></section>
    {camera && <Camera onCapture={chooseFile} onClose={() => setCamera(false)} />}
  </>
}
