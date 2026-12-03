import { useEffect, useState, type ReactNode } from 'react'
import { api } from '../api'
import { BackendContext, type BackendState } from './backend-state'
export function BackendProvider({ children }: { children: ReactNode }) {
  const [generation, setGeneration] = useState(0)
  const [state, setState] = useState<Omit<BackendState, 'refresh'>>({ health: null, models: [], classes: [], loading: true, error: '' })
  useEffect(() => {
    const controller = new AbortController()
    setState(previous => ({ ...previous, loading: true, error: '' }))
    Promise.allSettled([api.health(controller.signal), api.models(controller.signal), api.classes(controller.signal)]).then(([health, models, classes]) => {
      if (controller.signal.aborted) return
      setState({ health: health.status === 'fulfilled' ? health.value : null,
        models: models.status === 'fulfilled' ? models.value.models : [],
        classes: classes.status === 'fulfilled' ? classes.value.classes : [], loading: false,
        error: models.status === 'rejected' ? 'Backend unavailable. Start the local API and retry.' : classes.status === 'rejected' ? 'Class information is unavailable. Check the backend artifacts.' : '',
      })
    })
    return () => controller.abort()
  }, [generation])
  return <BackendContext.Provider value={{ ...state, refresh: () => setGeneration(value => value + 1) }}>{children}</BackendContext.Provider>
}
