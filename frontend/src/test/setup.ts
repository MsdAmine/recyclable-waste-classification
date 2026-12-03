import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'

vi.stubGlobal('matchMedia', vi.fn((query: string) => ({ matches: false, media: query, onchange: null, addListener: vi.fn(), removeListener: vi.fn(), addEventListener: vi.fn(), removeEventListener: vi.fn(), dispatchEvent: vi.fn() })))
vi.stubGlobal('ResizeObserver', class {
  constructor(private callback: ResizeObserverCallback) {}
  observe(target: Element) { this.callback([{ target, contentRect: { width: 600, height: 280 } } as ResizeObserverEntry], this as unknown as ResizeObserver) }
  unobserve() {}
  disconnect() {}
})
window.scrollTo = vi.fn()
URL.createObjectURL = vi.fn(() => 'blob:synthetic-test-image')
URL.revokeObjectURL = vi.fn()
HTMLElement.prototype.getBoundingClientRect = () => new DOMRect(0, 0, 600, 280)
HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', '') }
HTMLDialogElement.prototype.close = function () { this.removeAttribute('open') }

afterEach(() => { cleanup(); vi.restoreAllMocks() })
