import { createContext, useContext } from 'react'
import type { ClassInfo, Health, ModelAvailability } from '../types'

export type ConnectionState = 'connecting' | 'connected' | 'degraded' | 'disconnected'
export interface BackendState { health: Health | null; models: ModelAvailability[]; classes: ClassInfo[]; loading: boolean; connection: ConnectionState; error: string; refresh: () => void }
export const BackendContext = createContext<BackendState | null>(null)

export function useBackend() {
  const value = useContext(BackendContext)
  if (!value) throw new Error('BackendProvider is required')
  return value
}
