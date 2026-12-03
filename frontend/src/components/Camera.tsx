import { useEffect, useRef, useState } from 'react'
import { Camera as CameraIcon, X } from 'lucide-react'

export function Camera({ onCapture, onClose }: { onCapture: (file: File) => void; onClose: () => void }) {
  const video = useRef<HTMLVideoElement>(null)
  const dialog = useRef<HTMLDialogElement>(null)
  const stream = useRef<MediaStream | null>(null)
  const [ready, setReady] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    let cancelled = false
    dialog.current?.showModal()
    if (!navigator.mediaDevices?.getUserMedia) { setError('Camera access is unavailable. Use the file picker instead.'); return }
    navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false }).then(result => {
      if (cancelled) { result.getTracks().forEach(track => track.stop()); return }
      stream.current = result
      if (video.current) { video.current.srcObject = result; void video.current.play().catch(() => setError('Could not start the camera preview. Use the file picker instead.')) }
    }).catch(() => { if (!cancelled) setError('Camera permission was denied or no camera is available. You can still upload a photo.') })
    return () => { cancelled = true; stream.current?.getTracks().forEach(track => track.stop()); if (video.current) video.current.srcObject = null }
  }, [])
  function capture() {
    if (!video.current?.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = video.current.videoWidth
    canvas.height = video.current.videoHeight
    const context = canvas.getContext('2d')
    if (!context) { setError('Could not capture this photo. Use the file picker instead.'); return }
    context.drawImage(video.current, 0, 0)
    canvas.toBlob(blob => { if (blob) { onCapture(new File([blob], 'camera.jpg', { type: 'image/jpeg' })); onClose() } else setError('Could not capture this photo.') }, 'image/jpeg', .92)
  }
  return <dialog ref={dialog} className="camera-dialog" onCancel={onClose} aria-labelledby="camera-title">
    <div className="card-heading"><h2 id="camera-title">Capture a clear photo</h2><button className="icon-button" aria-label="Close camera" onClick={onClose}><X size={20} /></button></div>
    <p>Place one item in good light, against a simple background.</p>
    {error && <p role="alert" className="notice error">{error}</p>}
    <video ref={video} autoPlay playsInline muted onLoadedData={() => setReady(true)} aria-label="Live camera preview" />
    <button className="button primary full" onClick={capture} disabled={!ready || !!error}><CameraIcon size={18} /> Capture photo</button>
  </dialog>
}
