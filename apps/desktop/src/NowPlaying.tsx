import { useEffect, useState } from 'react'
import { desktop, type PlaybackState, type TrackRow } from './api'
import { Cover, useListening } from './Listening'
import { listeningTime, queueMovement } from './listeningDisplay'
import { PAGE_SIZE } from './trackWindow'

export function NowPlaying({ state, track, revision, busy, remove, move }: {
  state: PlaybackState | null
  track: TrackRow | null
  revision: number
  busy: boolean
  remove: (id: number) => void
  move: (id: number, earlier: boolean) => void
}) {
  const total = state?.upcoming ?? 0
  const queueRevision = state?.queueRevision
  const [page, setPage] = useState(0)
  const offset = Math.min(page * PAGE_SIZE, Math.max(0, Math.ceil(total / PAGE_SIZE) - 1) * PAGE_SIZE)
  const [queue, setQueue] = useState<{ offset: number; revision: number | undefined; trackId: number | undefined; total: number; rows?: TrackRow[]; error?: string } | null>(null)
  const trackId = track?.id
  const history = useListening(trackId ?? null, state?.historyRevision ?? 0)
  useEffect(() => {
    if (!total) return
    let current = true
    const context = { offset, revision: queueRevision, trackId, total }
    void desktop.upcomingPage(offset, PAGE_SIZE).then(rows => {
      if (current) setQueue({ ...context, rows })
    }).catch(error => {
      if (current) setQueue({ ...context, error: String(error) })
    })
    return () => { current = false }
  }, [offset, queueRevision, total, trackId, revision])

  const current = queue?.offset === offset && queue.revision === queueRevision &&
    queue.trackId === trackId && queue.total === total ? queue : null
  return <main className="now-playing library" data-testid="now-playing">
    <div className="heading"><h1>再生中</h1></div>
    {track ? <section className="now-track">
      <Cover trackId={track.id} revision={revision} />
      <div>
        <h2 data-testid="now-title">{track.title}</h2>
        <p>{track.artist ?? 'アーティスト不明'} · {track.album ?? 'アルバム不明'}</p>
        <dl className="metadata">
          <dt>出力形式</dt><dd data-testid="now-output">{state?.outputRate
            ? [state.outputRate.toLocaleString() + ' Hz', (state.outputChannels ?? '不明') + ' ch', state.outputEncoding]
              .filter(Boolean).join(' · ') : '出力なし'}</dd>
          <dt>聴取回数</dt><dd data-testid="now-play-count">{history?.summary?.count.toLocaleString() ?? '—'}</dd>
          <dt>最後の聴取</dt><dd data-testid="now-last-played">{history?.summary ? listeningTime(history.summary.lastAtMs) : '—'}</dd>
        </dl>
        {history?.error && <p role="alert">聴取の記録を取得できませんでした。{history.error}</p>}
      </div>
    </section> : <div className="empty">再生する曲をライブラリから選んでください。</div>}
    <section className="now-queue" data-testid="now-queue">
      <div className="heading"><h2>キュー</h2><span className="muted">{total.toLocaleString()} 曲</span>
        <div className="spacer" />
        {total > PAGE_SIZE && <>
          <button disabled={offset === 0} onClick={() => setPage(offset / PAGE_SIZE - 1)}>前のページ</button>
          <button disabled={offset + PAGE_SIZE >= total} onClick={() => setPage(offset / PAGE_SIZE + 1)}>次のページ</button>
        </>}
      </div>
      {!total ? <div className="empty">次の曲はありません。</div>
        : current?.error ? <p role="alert">キューを取得できませんでした。{current.error}</p>
        : !current?.rows ? <p role="status">読み込み中…</p>
        : <ol start={offset + 1} className="queue-rows">
          {current.rows.map((row, index) => {
            const movement = queueMovement(offset + index, total)
            return <li key={row.id} data-testid={'now-queue-track-' + row.id}>
              <span className="truncate">{row.title}</span><span className="muted truncate">{row.artist ?? '—'}</span>
              <button disabled={busy || !movement.earlier} aria-label={row.title + 'を前へ'} data-testid={'queue-earlier-' + row.id} onClick={() => move(row.id, true)}>↑</button>
              <button disabled={busy || !movement.later} aria-label={row.title + 'を後ろへ'} data-testid={'queue-later-' + row.id} onClick={() => move(row.id, false)}>↓</button>
              <button disabled={busy} aria-label={row.title + 'をキューから削除'} data-testid={'queue-remove-' + row.id} onClick={() => remove(row.id)}>削除</button>
            </li>
          })}
        </ol>}
    </section>
  </main>
}
