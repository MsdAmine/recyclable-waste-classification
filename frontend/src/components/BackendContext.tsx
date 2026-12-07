import { useEffect, useState, type ReactNode } from 'react'
import { api, ApiError } from '../api'
import { MODEL_IDS, MODEL_LABELS } from '../types'
import { BackendContext, type BackendState } from './backend-state'
export function BackendProvider({ children }: { children: ReactNode }) {
  const [generation, setGeneration] = useState(0)
  const [state, setState] = useState<Omit<BackendState, 'refresh'>>({ health: null, models: [], classes: [], loading: true, connection: 'connecting', error: '' })
  useEffect(() => {
    const controller = new AbortController()
    setState(previous => ({ ...previous, loading: true, connection: 'connecting', error: '' }))
    Promise.allSettled([api.health(controller.signal), api.models(controller.signal), api.classes(controller.signal), api.experiments(controller.signal)]).then(results => {
      if (controller.signal.aborted) return
      const [health, models, classes, experiments] = results
      const reachable = results.some(result => result.status === 'fulfilled' || (result.reason instanceof ApiError && result.reason.status > 0))
      const issues: string[] = []
      if (models.status === 'rejected') issues.push('Model availability could not be checked.')
      else for (const id of MODEL_IDS) {
        const model = models.value.models.find(item => item.model_id === id)
        if (!model?.available) issues.push(`${MODEL_LABELS[id]} is unavailable.`)
        if (!model?.metrics_available) issues.push(`Evaluation metrics for ${MODEL_LABELS[id]} are unavailable.`)
      }
      if (classes.status === 'rejected') issues.push('Class information is unavailable.')
      if (experiments.status === 'rejected') issues.push('Experiment histories are unavailable.')
      else if (experiments.value.status !== 'ok') {
        const unavailable = experiments.value.unavailable_models.map(id => MODEL_LABELS[id]).join(', ')
        issues.push(unavailable ? `Experiment artifacts for ${unavailable} are unavailable.` : 'Some experiment artifacts are unavailable.')
      }
      if (health.status === 'rejected') issues.push('Health status could not be checked.')
      else {
        if (health.value.evaluation_warning) issues.push(health.value.evaluation_warning)
        if (!health.value.ready && !issues.length) issues.push('The backend reports degraded readiness.')
      }
      const connection = !reachable ? 'disconnected' : issues.length ? 'degraded' : 'connected'
      setState({ health: health.status === 'fulfilled' ? health.value : null,
        models: models.status === 'fulfilled' ? models.value.models : [],
        classes: classes.status === 'fulfilled' ? classes.value.classes : [], loading: false, connection,
        error: connection === 'disconnected' ? 'Backend unavailable. Start the local API and retry.' : issues.join(' '),
      })
    })
    return () => controller.abort()
  }, [generation])
  return <BackendContext.Provider value={{ ...state, refresh: () => setGeneration(value => value + 1) }}>{children}</BackendContext.Provider>
}
