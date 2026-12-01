import { useEffect, useRef, useState } from 'react'
import { desktop, type PlaybackState, type TrackRow } from './api'
import { duration } from './format'

interface TransportProps {
  state: PlaybackState | null
  revision: number
  busy: boolean
  hasSelection: boolean
  toggle: () => void
  previous: () => void
  next: () => void
  seek: (position: number) => void
  volume: (volume: number) => void
  remove: (id: number) => void
}

export function Transport({ state, revision, busy, hasSelection, toggle, previous, next, seek, volume, remove }: TransportProps) {
  const track = state?.track
  const playing = state?.playing ?? false
  const length = track?.durationMs ?? null
  const upcoming = state?.upcoming ?? 0
  const [previewOpen, setPreviewOpen] = useState(false)
  const [preview, setPreview] = useState<TrackRow[]>([])
  const [previewError, setPreviewError] = useState<string | null>(null)
  const [dragPosition, setDragPosition] = useState<number | null>(null)
  const dragTrack = useRef<number | undefined>(undefined)
  const dragging = track && dragTrack.current === track.id
  const position = dragging ? dragPosition ?? state?.positionMs ?? 0 : state?.positionMs ?? 0

  useEffect(() => {
    if (!previewOpen) return
    let active = true
    void desktop.queuePreview().then(rows => {
      if (active) {
        setPreview(rows)
        setPreviewError(null)
      }
    }).catch(error => {
      if (active) setPreviewError(String(error))
    })
    return () => { active = false }
  }, [previewOpen, upcoming, track?.id, state?.queueRevision, revision])

  return <footer className="transport" aria-label="再生">
    <div className="transport-controls">
      <button aria-label="前の曲" disabled={busy || !state?.hasPrevious} onClick={previous}>⏮</button>
      <button className="primary play" aria-label={playing ? '一時停止' : '再生'}
        disabled={busy || (!track && !hasSelection)} onClick={toggle}>{playing ? '⏸' : '▶'}</button>
      <button aria-label="次の曲" data-testid="transport-next" disabled={busy || !upcoming} onClick={next}>⏭</button>
    </div>
    <div className="now">
      <div className="truncate" title={track?.title}>{track?.title ?? '再生する曲を選んでください'}</div>
      <div className="secondary truncate">{track?.artist ?? '—'}</div>
    </div>
    <div className="seek">
      <span className="secondary">{duration(position)}</span>
      <input
        aria-label="再生位置" aria-valuetext={duration(position)} type="range"
        min={0} max={length ? length - 1 : 0} step={1} value={position}
        disabled={busy || !length}
        onPointerDown={event => {
          event.currentTarget.setPointerCapture(event.pointerId)
          dragTrack.current = track?.id
          setDragPosition(position)
        }}
        onPointerUp={event => {
          if (dragging) seek(event.currentTarget.valueAsNumber)
          dragTrack.current = undefined
          setDragPosition(null)
        }}
        onPointerCancel={() => {
          dragTrack.current = undefined
          setDragPosition(null)
        }}
        onChange={event => {
          const value = event.currentTarget.valueAsNumber
          if (dragTrack.current !== undefined) setDragPosition(value)
          else seek(value)
        }}
      />
      <span className="secondary">{duration(length)}</span>
    </div>
    <label className="volume">
      音量
      <input aria-label="音量" type="range" min={0} max={1} step={0.01}
        value={state?.volume ?? 1} onChange={event => volume(event.currentTarget.valueAsNumber)} />
    </label>
    <span className="output-status">
      {state?.outputRate ? (state.outputRate / 1000) + ' kHz 出力' : '出力は未接続'}
      {' · 音切れ ' + (state?.underruns ?? 0) + ' 回'}
    </span>
    <details className="queue-menu" onToggle={event => setPreviewOpen(event.currentTarget.open)}>
      <summary>次に再生 {upcoming}</summary>
      <div className="queue-list panel">
        {previewError ? <span role="alert">{previewError}</span> : <>
          {upcoming === 0 && <span className="muted">次に再生する曲はありません</span>}
          {upcoming > 0 && preview.map(row => <div className="queue-row" key={row.id}>
            <span className="truncate" title={row.title}>{row.title}</span>
            <button disabled={busy} aria-label={row.title + ' をキューから除く'} onClick={() => remove(row.id)}>×</button>
          </div>)}
          {upcoming > preview.length && preview.length > 0 &&
            <span className="muted">ほか {upcoming - preview.length} 曲</span>}
        </>}
      </div>
    </details>
  </footer>
}
