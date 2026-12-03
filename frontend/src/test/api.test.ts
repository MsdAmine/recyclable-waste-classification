import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError } from '../api'
import { prediction } from './fixtures'

afterEach(() => vi.restoreAllMocks())
describe('typed API client', () => {
  it('submits multipart fields without setting a Content-Type boundary', async () => {
    const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify(prediction()), { status: 200 }))
    const image = new File(['image'], 'item.png', { type: 'image/png' })
    await api.predict(image, 'mobilenet_v2')
    const options = fetch.mock.calls[0][1]!
    expect(options.headers).toBeUndefined()
    expect(options.body).toBeInstanceOf(FormData)
    expect((options.body as FormData).get('image')).toBe(image)
    expect((options.body as FormData).get('model_id')).toBe('mobilenet_v2')
  })
  it.each([400, 413, 415, 422, 429, 503])('handles HTTP %s with a safe user-facing message', async status => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ detail: '/internal/path' }), { status }))
    try { await api.metrics(); expect.fail('Expected API failure') }
    catch (error) { expect(error).toBeInstanceOf(ApiError); expect((error as ApiError).status).toBe(status); expect((error as Error).message).not.toContain('/internal/path') }
  })
  it('accepts a degraded health body, rejects invalid predictions and network failures', async () => {
    const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(new Response(JSON.stringify({ status: 'degraded', ready: false }), { status: 503 }))
    expect((await api.health()).ready).toBe(false)
    fetch.mockResolvedValueOnce(new Response(JSON.stringify({ ...prediction(), confidence: 2 }), { status: 200 }))
    await expect(api.predict(new File(['image'], 'a.png'), 'mobilenet_v2')).rejects.toThrow('invalid prediction')
    fetch.mockRejectedValueOnce(new TypeError('network'))
    await expect(api.metrics()).rejects.toThrow('Cannot reach the local backend')
  })
})
