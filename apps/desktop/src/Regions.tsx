import { useEffect, useState, type FormEvent } from 'react'
import { desktop, type SavedRegion } from './api'

export function regionBounds(start: string, end: string, duration: number) {
  if (!/^\d+$/.test(start) || !/^\d+$/.test(end)) return null
  const startSample = Number(start)
  const endSample = Number(end)
  if (!Number.isSafeInteger(endSample) || startSample >= endSample || endSample > duration) return null
  return { startSample, endSample }
}

export function Regions({ trackId, sampleRate, durationSamples }: {
  trackId: number
  sampleRate: number | null
  durationSamples: number | null
}) {
  const [regions, setRegions] = useState<SavedRegion[] | null>(null)
  const [start, setStart] = useState('0')
  const [end, setEnd] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const bounds = durationSamples === null ? null : regionBounds(start, end, durationSamples)

  useEffect(() => {
    let current = true
    void desktop.listRegions(trackId).then(result => {
      if (current) setRegions(result)
    }).catch(reason => {
      if (current) setError('保存した範囲を読み込めませんでした。 ' + String(reason))
    })
    return () => { current = false }
  }, [trackId])

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!bounds || !regions || busy) return
    setBusy(true)
    setError(null)
    try {
      const saved = await desktop.saveRegion(trackId, bounds.startSample, bounds.endSample)
      setRegions(current => [...(current ?? []), saved])
    } catch (reason) {
      setError('範囲を保存できませんでした。 ' + String(reason))
    } finally {
      setBusy(false)
    }
  }

  function play(regionId: number) {
    setError(null)
    void desktop.playRegion(trackId, regionId).catch(reason => {
      setError('範囲を再生できませんでした。 ' + String(reason))
    })
  }

  return <section aria-label="保存した範囲">
    <strong>保存した範囲</strong>
    {sampleRate !== null && durationSamples !== null && <form onSubmit={save}>
      <div className="muted">1 秒あたり {sampleRate.toLocaleString()} サンプル</div>
      <div><label>開始（サンプル）<br />
        <input inputMode="numeric" size={12} value={start} onChange={event => setStart(event.target.value)} />
      </label></div>
      <div><label>終了（サンプル）<br />
        <input inputMode="numeric" size={12} value={end} onChange={event => setEnd(event.target.value)} />
      </label></div>
      <button type="submit" disabled={!bounds || !regions || busy}>範囲を保存</button>
    </form>}
    {regions?.map(region => <div key={region.id}>
      <span>{region.startSample.toLocaleString()} ～ {region.endSample.toLocaleString()} </span>
      <button type="button" onClick={() => play(region.id)}>再生</button>
    </div>)}
    {error && <div role="alert">{error}</div>}
  </section>
}
