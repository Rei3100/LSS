import { useEffect, useRef, useState } from 'react'
import { Channel, invoke } from '@tauri-apps/api/core'
import { open } from '@tauri-apps/plugin-dialog'
import { encodingEdits, selectionValue, showValues, tagDifferences, type Edit, type EncodingSelections, type TagChange, type TagSnapshot } from './tagEdits'

const fields: Record<string, string> = {
  title: 'タイトル', artist: 'アーティスト', artists: '参加アーティスト', album_artist: 'アルバムアーティスト',
  album: 'アルバム', track_number: '曲番号', track_total: '曲数', disc_number: '盤番号', disc_total: '盤数',
  year: '年', recording_date: '録音日', release_date: '発売日', original_release_date: '初出日',
  genre: 'ジャンル', composer: '作曲', lyricist: '作詞', arranger: '編曲', comment: 'コメント', lyrics: '歌詞',
}

interface Artwork {
  id: string
  label: string
  width: number | null
  height: number | null
  effectiveWidth: number | null
  effectiveHeight: number | null
  thumbnail: string | null
}

interface ExportResult {
  id: number
  title: string
  path: string | null
  error: string | null
}

const dimensions = (width: number | null, height: number | null) =>
  width && height ? width + ' × ' + height : '不明'

export function Tags({ ids, active, revision, changed }: {
  ids: number[]; active: boolean; revision: number; changed: () => void
}) {
  const [tracks, setTracks] = useState<TagSnapshot[]>([])
  const [loaded, setLoaded] = useState<{ ids: number[]; revision: number }>()
  const ready = loaded?.ids === ids && loaded.revision === revision
  const [tab, setTab] = useState<'tags' | 'art'>('tags')
  const [edits, setEdits] = useState<Record<string, Edit>>({})
  const [encodings, setEncodings] = useState<EncodingSelections>({})
  const [preview, setPreview] = useState(false)
  const [error, setError] = useState('')
  const [undo, setUndo] = useState(false)
  const [busy, setBusy] = useState(false)
  const running = useRef(false)
  const [artTrack, setArtTrack] = useState<number>()
  const [art, setArt] = useState<Artwork[] | null>(null)
  const [artError, setArtError] = useState('')
  const [picks, setPicks] = useState<Record<number, string>>({})
  const [zoom, setZoom] = useState(1)
  const [earlierFailures, setEarlierFailures] = useState<ExportResult[]>([])
  const [job, setJob] = useState<{ total: number; rows: ExportResult[]; running: boolean }>()
  const artId = ids.includes(artTrack ?? -1) ? artTrack : ids[0]

  useEffect(() => {
    if (!active || ready) return
    let current = true
    setError('')
    setEdits({})
    setEncodings({})
    setPreview(false)
    void invoke<TagSnapshot[]>('tag_snapshots', { ids }).then(result => {
      if (current) {
        setTracks(result)
        setLoaded({ ids, revision })
      }
    }).catch(reason => { if (current) setError(String(reason)) })
    return () => { current = false }
  }, [ids, revision, active, ready])

  useEffect(() => {
    let current = true
    setArt(null)
    setArtError('')
    if (tab === 'art' && artId !== undefined && active) {
      void invoke<Artwork[]>('tag_artwork', { id: artId }).then(result => {
        if (current) setArt(result)
      }).catch(reason => { if (current) setArtError(String(reason)) })
    }
    return () => { current = false }
  }, [tab, artId, active])

  const differences = ready ? tagDifferences(tracks, edits, encodingEdits(tracks, encodings)) : []
  const perTrack = new Map<number, typeof differences>()
  for (const row of differences) {
    const list = perTrack.get(row.id)
    if (list) list.push(row)
    else perTrack.set(row.id, [row])
  }

  async function run(work: () => Promise<void>) {
    if (running.current) return
    running.current = true
    setBusy(true)
    setError('')
    try {
      await work()
    } catch (reason) {
      setError(String(reason))
    } finally {
      running.current = false
      setBusy(false)
    }
  }

  function restore() {
    if (!undo) return
    void run(async () => {
      if (await invoke<boolean>('undo_tags')) {
        setUndo(false)
        changed()
      }
    })
  }

  useEffect(() => {
    if (!active) return
    function key(event: KeyboardEvent) {
      if (!event.ctrlKey || event.shiftKey || event.altKey || event.isComposing
        || event.key.toLowerCase() !== 'z' || !undo
        || (event.target instanceof Element && event.target.closest('input, textarea, select, [contenteditable]'))) return
      event.preventDefault()
      restore()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })

  function editField(field: string, edit?: Edit) {
    const next = { ...edits }
    if (edit) next[field] = edit
    else delete next[field]
    setEdits(next)
    setEncodings(current => Object.fromEntries(Object.entries(current).map(([id, values]) => {
      const remaining = { ...values }
      delete remaining[field]
      return [id, remaining]
    })))
  }

  function chooseEncoding(id: number, field: string, index: number, value: string) {
    setEncodings(current => ({
      ...current,
      [id]: {
        ...current[id],
        [field]: { ...current[id]?.[field], [index]: value },
      },
    }))
  }

  function save() {
    void run(async () => {
      const changes: TagChange[] = differences.map(({ id, field, before, after }) => ({ id, field, before, after }))
      setUndo(await invoke<boolean>('apply_tags', { changes }))
      changed()
    })
  }

  function exportCopies() {
    void run(async () => {
      const folder = await open({ directory: true, title: 'コピーの書き出し先を選択' })
      if (!folder) return
      if (job) setEarlierFailures(current => [...current, ...job.rows.filter(row => row.error)])
      setJob({ total: ids.length, rows: [], running: true })
      const progress = new Channel<ExportResult>()
      progress.onmessage = row => setJob(current => current && { ...current, rows: [...current.rows, row] })
      try {
        await invoke('export_tags', { ids, folder, artwork: picks, progress })
      } catch (reason) {
        const error = String(reason)
        throw error.startsWith('ffprobe:') ? 'ffprobe を利用できないため、書き出しを開始できませんでした。 ' + error : error
      } finally {
        setJob(current => current && { ...current, running: false })
      }
    })
  }

  const scale = zoom * Math.min(1, 240 / Math.max(1, ...(art ?? []).map(img => Math.max(img.width ?? 0, img.height ?? 0))))
  return <main className="tags-screen" data-testid="tags-screen">
    <header className="heading tags-heading">
      <h1>タグと画像</h1>
      <span className="muted">{ids.length.toLocaleString()} 曲を選択中</span>
      <div className="spacer" />
      <button data-testid="tags-undo" disabled={busy || !undo} onClick={restore}>元に戻す <kbd>Ctrl Z</kbd></button>
      <button data-testid="tags-export" disabled={busy || !ready || !tracks.length || !!differences.length}
        onClick={exportCopies}>タグを埋め込んだコピーを書き出す…</button>
    </header>
    {error && <div className="notice error" role="alert" data-testid="tags-error">{error}</div>}
    <div className="segments tags-tabs" aria-label="タグと画像の表示">
      <button data-testid="tags-tab-fields" aria-pressed={tab === 'tags'} onClick={() => setTab('tags')}>タグを編集</button>
      <button data-testid="tags-tab-artwork" aria-pressed={tab === 'art'} onClick={() => setTab('art')}>画像を比較</button>
    </div>
    <div className="tags-body">
      {!ids.length ? <p className="empty">ライブラリで曲を選ぶと、タグと画像を確認できます。</p>
        : !ready ? !error && <p className="empty" role="status">タグを読み込み中…</p>
        : tab === 'tags' ? <div className="tags-edit-layout">
          <fieldset disabled={busy || preview} className="tags-fields">
            <div className="tags-field tags-field-header"><span>項目</span><span>現在の値</span><span>操作</span><span>変更後の値</span></div>
            {Object.entries(fields).map(([field, label]) => {
              const current = selectionValue(tracks, field)
              const edit = edits[field]
              const corrected = tracks.some(track => track.overrides[field] !== undefined)
              const candidates = tracks.flatMap(track => (track.encodings[field] ?? []).map(candidate => ({ track, ...candidate })))
              return <div className="tags-field" key={field} data-testid={'tag-field-' + field}>
                <label htmlFor={'edit-' + field}>{label}</label>
                <div data-testid={'tag-value-' + field}>
                  {current.kind === 'mixed' ? <details><summary>混在（{current.distinct.length} 種類）</summary>
                    <ul>{current.distinct.map(values => <li key={JSON.stringify(values)}>{showValues(values)}</li>)}</ul>
                  </details> : current.kind === 'empty' ? <span className="muted">空</span>
                    : <><small className="muted">同じ値</small><div>{showValues(current.distinct[0])}</div></>}
                </div>
                <select id={'edit-' + field} data-testid={'tag-operation-' + field} value={edit?.kind ?? 'keep'}
                  onChange={event => {
                    const kind = event.target.value
                    if (kind === 'replace') editField(field, { kind, values: current.kind === 'same' ? current.distinct[0] : [''] })
                    else editField(field, kind === 'delete' || kind === 'reset' ? { kind } : undefined)
                  }}>
                  <option value="keep">そのまま</option><option value="replace">置き換え</option>
                  <option value="delete">削除</option><option value="reset" disabled={!corrected}>ファイルのタグに戻す</option>
                </select>
                {edit?.kind === 'replace'
                  ? <div className="tag-replacements">
                    {edit.values.map((value, index) => <div key={index}>
                      <textarea rows={1} value={value} aria-label={label + 'の変更後の値 ' + (index + 1)}
                        data-testid={'tag-replacement-' + field + '-' + index}
                        onChange={event => {
                          const values = [...edit.values]
                          values[index] = event.target.value
                          editField(field, { kind: 'replace', values })
                        }} />
                      {edit.values.length > 1 && <button aria-label="この値を除く" onClick={() =>
                        editField(field, { kind: 'replace', values: edit.values.filter((_, i) => i !== index) })}>−</button>}
                    </div>)}
                    <button onClick={() => editField(field, { kind: 'replace', values: [...edit.values, ''] })}>値を追加</button>
                  </div>
                  : <span className="muted">{edit?.kind === 'delete' ? '（空）' : edit?.kind === 'reset' ? '各曲のファイルのタグ' : '—'}</span>}
                {!!candidates.length && <details className="encoding-choices" data-testid={'tag-encoding-' + field}>
                  <summary>文字コードの候補（{candidates.length} 件）</summary>
                  {candidates.map(({ track, index, original, shiftJis }) => {
                    const chosen = encodings[track.id]?.[field]?.[index]
                    return <div key={track.id + ':' + index}>
                      <strong>{track.title || '曲 ' + track.id}</strong>
                      {[['元の表記', original], ['Shift_JIS', shiftJis]].map(([name, value]) =>
                        <button key={name} aria-pressed={chosen === value}
                          onClick={() => chooseEncoding(track.id, field, index, value)}>{name} · {value}</button>)}
                    </div>
                  })}
                </details>}
              </div>
            })}
          </fieldset>
          <aside className="panel tags-review">
            <h2>変更の確認</h2>
            <p>{perTrack.size.toLocaleString()} 曲 · {differences.length.toLocaleString()} 項目</p>
            <button data-testid="tags-preview" disabled={!differences.length || busy || preview} onClick={() => setPreview(true)}>差分を見る</button>
            {preview && <div data-testid="tags-differences">
              {[...perTrack].map(([id, rows]) => <section key={id} data-testid={'tag-diff-track-' + id}>
                <h3>{rows[0].title || '曲 ' + id}</h3>
                {rows.map(row => <div key={row.field} className="tag-difference">
                  <strong>{fields[row.field]}</strong>
                  <div className="tag-before">{showValues(row.oldValues)}</div>
                  <div className="tag-after">{showValues(row.newValues)}</div>
                  {row.after === null && <small>ファイルのタグに戻す</small>}
                  {row.after !== null && showValues(row.oldValues) === showValues(row.newValues) && <small>この表記を訂正として保存</small>}
                </div>)}
              </section>)}
              <div className="tag-actions">
                <button disabled={busy} onClick={() => setPreview(false)}>編集に戻る</button>
                <button className="primary" data-testid="tags-confirm" disabled={busy} onClick={save}>ライブラリに保存</button>
              </div>
            </div>}
          </aside>
        </div> : <section className="tags-artwork" data-testid="tag-artwork">
          <div className="tag-actions">
            <label>曲 <select data-testid="artwork-track" value={artId} onChange={event => setArtTrack(Number(event.target.value))}>
              {tracks.map(track => <option key={track.id} value={track.id}>{track.title || '曲 ' + track.id}</option>)}
            </select></label>
            <label>共通倍率 <select data-testid="artwork-zoom" value={zoom} onChange={event => setZoom(Number(event.target.value))}>
              <option value={0.5}>50%</option><option value={1}>100%</option><option value={2}>200%</option>
            </select></label>
            {artId !== undefined && picks[artId] && <button data-testid="artwork-reset" disabled={busy} onClick={() => setPicks(current => {
              const next = { ...current }
              delete next[artId]
              return next
            })}>元の埋め込み画像を使う</button>}
          </div>
          {artError ? <p role="alert">{artError}</p> : art === null ? <p role="status">画像を読み込み中…</p>
            : !art.length ? <p>画像がありません。</p> : <div className="artwork-gallery">
              {art.map((image, index) => <div className="panel artwork-candidate" key={image.id + ':' + index}>
                <button data-testid={'artwork-pick-' + index} aria-pressed={artId !== undefined && picks[artId] === image.id}
                  disabled={busy || !image.thumbnail} onClick={() => {
                    if (artId !== undefined) setPicks(current => ({ ...current, [artId]: image.id }))
                  }}>書き出しに使う</button>
                <div className="artwork-preview">
                  {image.thumbnail && <img src={image.thumbnail} alt={image.label}
                    style={{ width: Math.max(1, (image.width ?? 1) * scale) }} />}
                </div>
                <strong>{image.label}</strong>
                <div>{dimensions(image.width, image.height)}</div>
                <div className="muted">実質 {image.effectiveWidth ? '約 ' : ''}{dimensions(image.effectiveWidth, image.effectiveHeight)}</div>
                {!image.thumbnail && <div className="muted">プレビューを作れませんでした。</div>}
              </div>)}
            </div>}
        </section>}
    </div>
    {job && <section className="panel tags-job" data-testid="tags-export-job">
      <div className="tag-actions">
        <strong>コピーの書き出し</strong>
        <progress max={job.total} value={job.rows.length} />
        <span role="status">{job.rows.length} / {job.total} 曲{job.running ? ' · 処理中' : job.rows.length === job.total ? ' · 終了' : ' · 中断'}</span>
      </div>
      <ul>{job.rows.map(row => <li key={row.id} className={row.error ? 'error' : undefined}>
        {row.title || '曲 ' + row.id} · {row.error ?? row.path}
      </li>)}</ul>
      {!!earlierFailures.length && <details data-testid="tags-earlier-export-errors">
        <summary>以前の書き出しの失敗（{earlierFailures.length} 件）</summary>
        <ul>{earlierFailures.map((row, i) => <li key={i} className="error">{row.title || '曲 ' + row.id} · {row.error}</li>)}</ul>
      </details>}
    </section>}
  </main>
}
