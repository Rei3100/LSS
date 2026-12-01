import { useEffect, useState } from 'react'
import { desktop, type ListeningSummary } from './api'
import { duration } from './format'
import { listeningStatus, listeningTime } from './listeningDisplay'

export function useListening(trackId: number | null, revision: number) {
  const [value, setValue] = useState<{ id: number; summary?: ListeningSummary; error?: string } | null>(null)
  useEffect(() => {
    if (trackId === null) return
    let current = true
    void desktop.history(trackId).then(summary => {
      if (current) setValue({ id: trackId, summary })
    }).catch(error => {
      if (current) setValue({ id: trackId, error: String(error) })
    })
    return () => { current = false }
  }, [trackId, revision])
  return value?.id === trackId ? value : null
}

export function Cover({ trackId, revision = 0 }: { trackId: number | null; revision?: number }) {
  const [image, setImage] = useState<{ trackId: number; revision: number; url: string } | null>(null)
  useEffect(() => {
    if (trackId === null) return
    let current = true
    void desktop.cover(trackId).then(url => {
      if (current) setImage(url ? { trackId, revision, url } : null)
    }).catch(() => { if (current) setImage(null) })
    return () => { current = false }
  }, [trackId, revision])
  return <div className="library-cover" data-testid="cover-artwork">
    {image && image.trackId === trackId && image.revision === revision
      ? <img src={image.url} alt="アートワーク" />
      : <span className="muted" aria-label="アートワークなし">♪</span>}
  </div>
}

export function ListeningHistory({ trackId, revision }: { trackId: number; revision: number }) {
  const value = useListening(trackId, revision)
  return <section data-testid="listening-history">
    <h2>聴取の記録</h2>
    {value?.error ? <p role="alert">聴取の記録を取得できませんでした。{value.error}</p>
      : !value?.summary ? <p role="status">読み込み中…</p>
      : value.summary.recent.length === 0 ? <p className="muted">聴取の記録はまだありません。</p>
      : <ul className="listening-rows">
        {value.summary.recent.map(entry => <li key={entry.id} data-testid="listening-history-row">
          <time dateTime={new Date(entry.startedAtMs).toISOString()}>{listeningTime(entry.startedAtMs)}</time>
          <span>{listeningStatus(entry)}</span>
          <span className="muted">{duration(entry.listenedMs)}</span>
        </li>)}
      </ul>}
  </section>
}
