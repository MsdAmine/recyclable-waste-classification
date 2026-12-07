import { useEffect, useState } from 'react'
import { BarChart3, CheckCircle2, Clock3, Database, FlaskConical, RefreshCw } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { CLASS_NAMES, MODEL_IDS, MODEL_LABELS, MODEL_COLORS, type ExperimentsResponse, type Metrics, type MetricsResponse, type ModelId } from '../types'
import { duration, milliseconds, percent, titleCase } from '../format'

export function Insights() {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null)
  const [experiments, setExperiments] = useState<ExperimentsResponse | null>(null)
  const [selected, setSelected] = useState<ModelId>('mobilenet_v2')
  const [detail, setDetail] = useState<Metrics | null>(null)
  const [detailError, setDetailError] = useState('')
  const [errors, setErrors] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  const [retry, setRetry] = useState(0)
  const [normalized, setNormalized] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    setLoading(true); setErrors([])
    Promise.allSettled([api.metrics(controller.signal), api.experiments(controller.signal)]).then(([metricResult, experimentResult]) => {
      if (controller.signal.aborted) return
      setMetrics(metricResult.status === 'fulfilled' ? metricResult.value : null)
      setExperiments(experimentResult.status === 'fulfilled' ? experimentResult.value : null)
      setErrors([metricResult.status === 'rejected' ? 'Evaluation metrics are unavailable. Check the local API and evaluation artifacts.' : '',
        experimentResult.status === 'rejected' ? 'Training histories and experiment metadata are unavailable.' : '',
        metricResult.status === 'fulfilled' && metricResult.value.status !== 'ok' ? 'Some model metrics are unavailable.' : '',
        experimentResult.status === 'fulfilled' && experimentResult.value.status !== 'ok' ? 'Some experiment artifacts are missing or inconsistent.' : '',
      ].filter(Boolean))
      setLoading(false)
    })
    return () => controller.abort()
  }, [retry])
  useEffect(() => {
    const controller = new AbortController()
    setDetail(null); setDetailError('')
    api.modelMetrics(selected, controller.signal).then(response => { if (!controller.signal.aborted) setDetail(response.metrics) })
      .catch(() => { if (!controller.signal.aborted) setDetailError(`Detailed metrics for ${MODEL_LABELS[selected]} are unavailable.`) })
    return () => controller.abort()
  }, [selected, retry])
  const comparison = MODEL_IDS.flatMap(id => {
    const metric = metrics?.models[id]
    return metric ? [{ id, name: MODEL_LABELS[id], accuracy: metric.accuracy, f1: metric.macro_f1,
      mean: metric.latency.mean_ms, median: metric.latency.median_ms, p95: metric.latency.p95_ms }] : []
  })
  const performance = [{ name: 'Accuracy', ...Object.fromEntries(comparison.map(row => [row.id, row.accuracy])) },
    { name: 'Macro F1', ...Object.fromEntries(comparison.map(row => [row.id, row.f1])) }]
  const latency = (['mean', 'median', 'p95'] as const).map(key => ({ name: key === 'p95' ? 'p95' : titleCase(key),
    ...Object.fromEntries(comparison.map(row => [row.id, row[key]])) }))
  const perClass = CLASS_NAMES.map(name => ({ name: titleCase(name),
    ...Object.fromEntries(MODEL_IDS.map(id => [id, metrics?.models[id]?.per_class[name]['f1-score']])) }))
  const experiment = experiments?.models[selected]
  const matrix = detail ? normalized ? detail.normalized_confusion_matrix : detail.confusion_matrix : null
  const maximum = matrix ? Math.max(1, ...matrix.flat()) : 1
  return <>
    <section className="hero"><p className="eyebrow"><FlaskConical size={15} /> TRANSPARENCY, BY DESIGN</p><h1>Good decisions deserve<br /><span>clear evidence.</span></h1><p className="hero-copy">Three architectures. One held-out test set. Explore what the models learned, where they succeed, and where they still fall short.</p></section>
    <div className="insights-intro"><p><CheckCircle2 size={18} /> MobileNetV2 remains the <strong>default balanced option</strong>. Compare the recorded accuracy and computational cost without tuning on test results.</p><button className="button secondary compact" disabled={loading} onClick={() => setRetry(value => value + 1)}><RefreshCw size={16} /> Refresh data</button></div>
    {errors.map(error => <p key={error} className="notice" role="alert">{error}</p>)}
    {loading && <p className="notice" role="status">Loading actual experiment artifacts…</p>}
    {metrics && <>
      <section className="summary-grid" aria-label="Test performance overview">{MODEL_IDS.map(id => {
        const value = metrics.models[id]
        return <article className={`panel metric-summary ${id === 'mobilenet_v2' ? 'featured' : ''}`} key={id}><div className="card-heading"><span className="eyebrow"><ModelKey id={id} /></span>{id !== 'custom_cnn' && <span className="quiet-tag">Transfer learning</span>}</div>{value ? <><strong className="large-metric">{percent(value.accuracy)}</strong><p>Held-out test accuracy</p><div className="metric-summary-bottom"><span>Macro F1 <strong>{percent(value.macro_f1)}</strong></span><span><Database size={14} /> {value.sample_count} images</span></div></> : <p className="missing-data">Metrics unavailable</p>}</article>
      })}</section>
      <section className="panel table-panel"><div className="card-heading"><div><p className="eyebrow">SIDE BY SIDE</p><h2>More than an accuracy score.</h2></div><BarChart3 size={23} /></div><div className="table-scroll"><table><caption className="sr-only">Actual held-out model metrics</caption><thead><tr><th scope="col">Test metric</th>{MODEL_IDS.map(id => <th scope="col" key={id}><ModelKey id={id} /></th>)}</tr></thead><tbody>{([['Accuracy', 'accuracy'], ['Macro precision', 'macro_precision'], ['Macro recall', 'macro_recall'], ['Macro F1-score', 'macro_f1'], ['Weighted F1-score', 'weighted_f1'], ['Unweighted test loss', 'sparse_categorical_crossentropy']] as const).map(([label, key]) => <tr key={key}><th scope="row">{label}</th>{MODEL_IDS.map(id => <td key={id}>{metrics.models[id] ? key === 'sparse_categorical_crossentropy' ? metrics.models[id][key].toFixed(4) : percent(metrics.models[id][key]) : 'Unavailable'}</td>)}</tr>)}</tbody></table></div></section>
      {comparison.length > 0 && <section className="charts-grid"><article className="panel"><h2>Test performance</h2><p className="chart-subtitle">Accuracy and macro F1 · higher is better</p><div className="chart" role="img" aria-label="Accuracy and macro F1 comparison"><ResponsiveContainer width="100%" height="100%"><BarChart data={performance} barGap={8}><CartesianGrid vertical={false} stroke="var(--border)" /><XAxis dataKey="name" tickLine={false} axisLine={false} /><YAxis domain={[0, 1]} tickFormatter={value => percent(value)} width={48} tickLine={false} axisLine={false} /><Tooltip formatter={value => percent(Number(value))} /><Legend />{comparison.map(row => <Bar key={row.id} dataKey={row.id} name={row.name} fill={MODEL_COLORS[row.id]} radius={[4, 4, 0, 0]} isAnimationActive={false} />)}</BarChart></ResponsiveContainer></div></article>
        <article className="panel"><h2>CPU inference latency</h2><p className="chart-subtitle">Single-image latency in milliseconds · lower is faster</p><div className="chart" role="img" aria-label="CPU latency comparison"><ResponsiveContainer width="100%" height="100%"><BarChart data={latency}><CartesianGrid vertical={false} stroke="var(--border)" /><XAxis dataKey="name" tickLine={false} axisLine={false} /><YAxis width={48} tickLine={false} axisLine={false} /><Tooltip formatter={value => milliseconds(Number(value))} /><Legend />{comparison.map(row => <Bar key={row.id} dataKey={row.id} name={row.name} fill={MODEL_COLORS[row.id]} isAnimationActive={false} />)}</BarChart></ResponsiveContainer></div><div className="latency-values">{comparison.map(row => <span key={row.name}>{row.name}: mean <strong>{milliseconds(row.mean)}</strong>, median {milliseconds(row.median)}, p95 {milliseconds(row.p95)}</span>)}</div></article></section>}
      <section className="panel"><h2>Every category counts.</h2><p className="chart-subtitle">Per-class test F1. Minority classes can be hidden by overall accuracy.</p><div className="chart" role="img" aria-label="Per-class F1 comparison"><ResponsiveContainer width="100%" height="100%"><BarChart data={perClass}><CartesianGrid vertical={false} stroke="var(--border)" /><XAxis dataKey="name" tickLine={false} axisLine={false} interval={0} /><YAxis width={48} domain={[0, 1]} tickFormatter={value => percent(value)} tickLine={false} axisLine={false} /><Tooltip formatter={value => percent(Number(value))} /><Legend />{MODEL_IDS.filter(id => metrics.models[id]).map(id => <Bar key={id} dataKey={id} name={MODEL_LABELS[id]} fill={MODEL_COLORS[id]} isAnimationActive={false} />)}</BarChart></ResponsiveContainer></div></section>
    </>}
    <section className="detail-section"><div className="section-heading"><div><p className="eyebrow">A CLOSER LOOK</p><h2>Follow the learning.</h2></div><div className="segmented" aria-label="Detailed model selection">{MODEL_IDS.map(id => <button key={id} aria-pressed={selected === id} onClick={() => setSelected(id)}><ModelKey id={id} /></button>)}</div></div>
      {detailError && <p className="notice" role="alert">{detailError}</p>}
      {detail && <><div className="panel table-panel"><h3>{MODEL_LABELS[selected]} · per-class metrics</h3><div className="table-scroll"><table><caption className="sr-only">{MODEL_LABELS[selected]} per-class test metrics</caption><thead><tr><th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1-score</th><th scope="col">Support</th></tr></thead><tbody>{CLASS_NAMES.map(name => <tr key={name}><th scope="row">{titleCase(name)}</th><td>{percent(detail.per_class[name].precision)}</td><td>{percent(detail.per_class[name].recall)}</td><td>{percent(detail.per_class[name]['f1-score'])}</td><td>{detail.per_class[name].support}</td></tr>)}</tbody></table></div></div>
        <div className="panel confusion-panel"><div className="card-heading"><div><h3>Where predictions land</h3><p className="chart-subtitle">Rows are actual classes. Columns are predicted classes.</p></div><div className="segmented"><button aria-pressed={!normalized} onClick={() => setNormalized(false)}>Raw counts</button><button aria-pressed={normalized} onClick={() => setNormalized(true)}>Row-normalized</button></div></div><div className="table-scroll"><table className="confusion-matrix"><caption>{MODEL_LABELS[selected]} · {normalized ? 'row-normalized confusion matrix' : 'raw confusion matrix'}</caption><thead><tr><th scope="col">Actual / Predicted</th>{CLASS_NAMES.map(name => <th scope="col" key={name}>{titleCase(name)}</th>)}</tr></thead><tbody>{matrix?.map((row, i) => <tr key={CLASS_NAMES[i]}><th scope="row">{titleCase(CLASS_NAMES[i])}</th>{row.map((value, j) => <td key={j} style={{ background: `color-mix(in srgb, ${MODEL_COLORS[selected]} ${Math.round((normalized ? value : value / maximum) * 20)}%, var(--surface))` }}>{normalized ? percent(value) : value}</td>)}</tr>)}</tbody></table></div></div></>}
      {experiment ? <>
        <div className="experiment-facts"><div><span>Parameters</span><strong>{experiment.parameters.toLocaleString('en-US')}</strong></div><div><span>Training batch size</span><strong>{experiment.training_batch_size}</strong></div><div><span>Training duration</span><strong>{duration(experiment.training_duration_seconds)}</strong></div><div><span>Saved checkpoint</span><strong>{(experiment.checkpoint_size_bytes / 1024 ** 2).toFixed(2)} MiB</strong></div><div><span>Selected checkpoint</span><strong>{experiment.selected_stage === 'stage2' ? 'Fine-tuned' : experiment.selected_stage === 'stage1' ? 'Feature extraction' : 'Baseline'} · epoch {experiment.best_epoch}</strong></div></div>
        <section className="charts-grid">{(['accuracy', 'loss'] as const).map(metric => <article className="panel" key={metric}><h3>{titleCase(metric)} across epochs</h3><p className="chart-subtitle">Actual training history · {MODEL_LABELS[selected]}</p><div className="chart" role="img" aria-label={`${MODEL_LABELS[selected]} training and validation ${metric}`}><ResponsiveContainer width="100%" height="100%"><LineChart data={experiment.history}><CartesianGrid stroke="var(--border)" vertical={false} /><XAxis dataKey="epoch" type="number" domain={['dataMin', 'dataMax']} allowDecimals={false} tickLine={false} axisLine={false} /><YAxis width={48} tickFormatter={value => metric === 'accuracy' ? percent(value) : Number(value).toFixed(1)} tickLine={false} axisLine={false} /><Tooltip /><Legend /><Line type="linear" dataKey={metric} name="Training" stroke={MODEL_COLORS[selected]} strokeWidth={2} dot={false} isAnimationActive={false} /><Line type="linear" dataKey={`val_${metric}`} name="Validation" stroke={MODEL_COLORS[selected]} strokeDasharray="5 3" strokeWidth={2} dot={false} isAnimationActive={false} />{experiment.fine_tuning_start_epoch && <ReferenceLine x={experiment.fine_tuning_start_epoch - .5} stroke="var(--muted)" strokeDasharray="4 4" label={{ value: 'Fine-tuning', position: 'insideTopRight', fill: 'var(--muted)' }} />}</LineChart></ResponsiveContainer></div></article>)}</section>
        {experiment.fine_tuning_start_epoch && <p className="fine-print stage-note">Feature extraction ends after epoch {experiment.fine_tuning_start_epoch - 1}. Fine-tuning begins at epoch {experiment.fine_tuning_start_epoch}, with a newly compiled optimizer and lower learning rate. The best checkpoint is selected across both stages by validation loss.</p>}
        <details className="panel history-details"><summary>Accessible epoch-by-epoch history</summary><div className="table-scroll"><table><caption className="sr-only">Full training and validation history</caption><thead><tr><th>Epoch</th><th>Stage</th><th>Training accuracy</th><th>Validation accuracy</th><th>Training loss</th><th>Validation loss</th></tr></thead><tbody>{experiment.history.map(point => <tr key={point.epoch}><td>{point.epoch}</td><td>{point.stage}</td><td>{percent(point.accuracy)}</td><td>{percent(point.val_accuracy)}</td><td>{point.loss.toFixed(4)}</td><td>{point.val_loss.toFixed(4)}</td></tr>)}</tbody></table></div></details>
      </> : !loading && <p className="notice">Training history for {MODEL_LABELS[selected]} is unavailable. No curves or experiment values are estimated.</p>}
    </section>
    {experiments && <section className="panel table-panel"><h2>Model footprint</h2><p className="chart-subtitle">Checkpoint size is disk storage, not runtime RAM consumption.</p><div className="table-scroll"><table><thead><tr><th>Model</th><th>Parameters</th><th>Training batch size</th><th>Training time</th><th>Checkpoint size (disk)</th></tr></thead><tbody>{MODEL_IDS.map(id => { const item = experiments.models[id]; return <tr key={id}><th scope="row"><ModelKey id={id} /></th><td>{item ? item.parameters.toLocaleString('en-US') : 'Unavailable'}</td><td>{item ? item.training_batch_size : 'Unavailable'}</td><td>{item ? duration(item.training_duration_seconds) : 'Unavailable'}</td><td>{item ? `${(item.checkpoint_size_bytes / 1024 ** 2).toFixed(2)} MiB` : 'Unavailable'}</td></tr> })}</tbody></table></div></section>}
    <section className="method-note"><Clock3 size={22} /><div><h3>Read the conditions, not just the scores.</h3><p>Available models use the same held-out test manifest, alphabetical labels, evaluation batch size 32 and unweighted test loss. No extra normalization or augmentation is applied. Macro scores include all six classes with zero-division handled as zero.</p><p>{experiments?.benchmark.warmup_iterations != null && experiments.benchmark.repeats != null ? `CPU latency uses batch size ${experiments.benchmark.batch_size}, ${experiments.benchmark.warmup_iterations} warm-up calls and ${experiments.benchmark.repeats} repetitions. ` : 'Detailed benchmark settings are currently unavailable. '}Timing excludes model loading and image preprocessing. Shared CPU load, caching and hardware affect latency. Training loss is class-weighted; validation loss is not. Exact-duplicate label conflicts, class imbalance and the small, mostly plain-background dataset limit generalization. These results do not establish real-world recyclability.</p></div></section>
  </>
}

function ModelKey({ id }: { id: ModelId }) {
  return <span className="model-key"><span className="model-swatch" style={{ background: MODEL_COLORS[id] }} aria-hidden="true" />{MODEL_LABELS[id]}</span>
}
