import { useEffect, useRef, useState, type FormEvent } from 'react'
import type { TrackRow } from './api'
import { audioFormat, duration } from './format'
import { extraction, poll, type ExtractionResult } from './extractionApi'

const presets = ['ボーカルだけ', 'ベースとギター', 'ドラムだけ', '音楽だけ', '雨の音を除く']

export function ExtractDialog({ track, close, openJobs }: {
  track: TrackRow
  close: () => void
  openJobs: (id: number) => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [request, setRequest] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [jobId, setJobId] = useState<number | null>(null)

  useEffect(() => { dialog.current?.showModal() }, [])

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!request.trim() || busy || jobId !== null) return
    setBusy(true)
    setError(null)
    try {
      setJobId(await extraction.submit(track.id, request))
    } catch (reason) {
      setError(String(reason))
    } finally {
      setBusy(false)
    }
  }

  return <dialog ref={dialog} className="extract-dialog" data-testid="extract-dialog"
    aria-labelledby="extract-title" onCancel={event => {
      event.preventDefault()
      if (!busy) close()
    }}>
    <header className="topbar">
      <h1 id="extract-title">欲しい音の取り出し</h1>
      <div className="spacer" />
      <button type="button" disabled={busy} onClick={close} data-testid="extract-close">閉じる</button>
    </header>
    <form className="extract-form" onSubmit={submit}>
      <label htmlFor="extract-request">欲しい音を言葉で</label>
      <div className="extraction-actions">
        <input id="extract-request" data-testid="extract-request" value={request} maxLength={500}
          autoFocus disabled={busy || jobId !== null} placeholder="例：ボーカルだけ"
          onChange={event => setRequest(event.currentTarget.value)} />
        <button className="primary" data-testid="extract-submit" disabled={busy || jobId !== null || !request.trim()}>
          {busy ? '投入中…' : '取り出す'}
        </button>
      </div>
      <div className="extraction-actions">
        {presets.map((preset, index) => <button key={preset} type="button" data-testid={'extract-preset-' + index}
          disabled={busy || jobId !== null} aria-pressed={request === preset} onClick={() => setRequest(preset)}>{preset}</button>)}
      </div>
      <section className="extract-source" aria-label="入力と範囲">
        <h2>{track.title}</h2>
        <span className="secondary">全体 · {duration(track.durationMs)} · {audioFormat(track)}</span>
        <span className="muted">方式は指定に合わせて自動で選びます。結果は曲の「派生」に保存します。</span>
      </section>
      {error && <div role="alert" className="error">処理を投入できませんでした。 {error}</div>}
      {jobId !== null && <div className="extraction-actions" data-testid="extract-submitted">
        <span role="status">処理を投入しました。</span>
        <button type="button" onClick={() => openJobs(jobId)} data-testid="extract-open-jobs">処理を開く</button>
      </div>}
    </form>
  </dialog>
}

const resultStatus = { done: '完了', none: '含まれていない', held: '未確定', unsupported: '対応していない指定' }

const inputHoldReasons = new Map([
  ['ambiguous_stereo_mix', 'ステレオ音声が複数あり、完成版のミックスを一つに絞れませんでした。'],
  ['no_eligible_stereo_mix', '完成版のステレオミックスとして使える音声が見つかりませんでした。'],
])

export function DerivedResults({ trackId, play }: { trackId: number, play: (id: number) => void }) {
  const [results, setResults] = useState<ExtractionResult[] | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => poll(() => extraction.results(trackId), value => {
    setResults(value)
    setError(null)
  }, setError), [trackId])

  return <div data-testid="derived-results" className="derived-results">
    {error && <span role="alert" className="error">結果を取得できませんでした。 {error}</span>}
    {!error && results === null && <span role="status">結果を読み込み中…</span>}
    {!error && results?.length === 0 && <span className="muted">取り出しの結果はまだありません。</span>}
    {results?.map(result => <div key={result.id} className="extract-source" data-testid={'derived-result-' + result.id}
      data-result-status={result.status}>
      <strong>{result.label}</strong>
      <span className="extraction-state">{resultStatus[result.status]}</span>
      {result.status === 'held' && <span className="muted">{inputHoldReasons.get(result.details?.reason ?? '')}</span>}
      {result.status === 'done' && <button onClick={() => play(result.id)} data-testid={'derived-play-' + result.id}>再生</button>}
    </div>)}
  </div>
}
