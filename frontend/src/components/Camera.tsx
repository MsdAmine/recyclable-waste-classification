import { useEffect, useRef, useState } from 'react'
import { Camera as CameraIcon, X } from 'lucide-react'

export function Camera({ onCapture, onClose }: { onCapture: (file: File) => void; onClose: () => void }) {
  const video = useRef<HTMLVideoElement>(null)
  const dialog = useRef<HTMLDialogElement>(null)
  const stream = useRef<MediaStream | null>(null)
  const session = useRef(0)
  const closed = useRef(false)
  const capturePending = useRef(false)
  const [ready, setReady] = useState(false)
  const [capturing, setCapturing] = useState(false)
  const [error, setError] = useState('')
  function stopStream() {
    stream.current?.getTracks().forEach(track => track.stop())
    stream.current = null
    if (video.current) video.current.srcObject = null
  }
  function endSession() {
    closed.current = true
    session.current++
    capturePending.current = false
    stopStream()
  }
  function close() { if (!closed.current) { endSession(); onClose() } }
  useEffect(() => {
    const current = ++session.current
    closed.current = false
    const element = video.current
    dialog.current?.showModal()
    if (!navigator.mediaDevices?.getUserMedia) setError('Camera access is unavailable. Use the file picker instead.')
    else navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false }).then(result => {
      if (closed.current || current !== session.current) { result.getTracks().forEach(track => track.stop()); return }
      stream.current = result
      if (element) {
        element.srcObject = result
        void element.play().catch(() => {
          if (!closed.current && current === session.current) { stopStream(); setError('Could not start the camera preview. Use the file picker instead.') }
        })
      }
    }).catch(() => { if (!closed.current && current === session.current) setError('Camera permission was denied or no camera is available. You can still upload a photo.') })
    return () => { endSession(); if (element) element.srcObject = null }
  }, [])
  function capture() {
    if (closed.current || capturePending.current || !ready || !stream.current || !video.current?.videoWidth) return
    const current = session.current
    capturePending.current = true
    setCapturing(true)
    const canvas = document.createElement('canvas')
    canvas.width = video.current.videoWidth
    canvas.height = video.current.videoHeight
    const context = canvas.getContext('2d')
    try {
      if (!context) throw new Error('Canvas is unavailable')
      context.drawImage(video.current, 0, 0)
      canvas.toBlob(blob => {
        if (closed.current || current !== session.current) return
        if (!blob) { capturePending.current = false; setCapturing(false); setError('Could not capture this photo.'); return }
        endSession()
        onCapture(new File([blob], 'camera.jpg', { type: 'image/jpeg' }))
        onClose()
      }, 'image/jpeg', .92)
    } catch {
      if (!closed.current && current === session.current) { capturePending.current = false; setCapturing(false); setError('Could not capture this photo. Use the file picker instead.') }
    }
  }
  return <dialog ref={dialog} className="camera-dialog" onCancel={event => { event.preventDefault(); close() }} onClose={close} aria-labelledby="camera-title">
    <div className="card-heading"><h2 id="camera-title">Capture a clear photo</h2><button className="icon-button" aria-label="Close camera" onClick={close}><X size={20} /></button></div>
    <p>Place one item in good light, against a simple background.</p>
    {error && <p role="alert" className="notice error">{error}</p>}
    <video ref={video} autoPlay playsInline muted onLoadedData={() => { if (!closed.current && stream.current) setReady(true) }} aria-label="Live camera preview" />
    <button className="button primary full" onClick={capture} disabled={!ready || !!error || capturing}><CameraIcon size={18} />{capturing ? 'Capturing…' : 'Capture photo'}</button>
  </dialog>
}
