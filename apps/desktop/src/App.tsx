import { TesterTools } from './TesterTools'
import product from '../../../product.json'
import { useCallback, useEffect, useRef, useState } from 'react'
import { listen } from '@tauri-apps/api/event'
import { getCurrentWebview } from '@tauri-apps/api/webview'
import { open } from '@tauri-apps/plugin-dialog'
import { desktop, type LibraryView, type PlaybackState, type ImportCandidate, type Registration, type ScanProgress, type TrackRow } from './api'
import { ImportScreen, type SourceEntry } from './Import'
import { JobsScreen } from './Jobs'
import { extraction } from './extractionApi'
import { defaultSelection, toggleSelection } from './importSelection'
import { Library, type ViewSection } from './Library'
import { NowPlaying } from './NowPlaying'
import { Transport } from './Transport'
import { Tags } from './Tags'

type Theme = 'system' | 'light' | 'dark'
const futureSections = [
  ['◐', '取り出し'], ['∿', '編集'], ['⇄', '比較'], ['✦', '発見'],
]

function readTheme(): Theme {
  const saved = localStorage.getItem('theme')
  return saved === 'light' || saved === 'dark' ? saved : 'system'
}

export function App() {
  const [screen, setScreen] = useState<'library' | 'import' | 'tags' | 'jobs' | 'now'>('library')
  const [section, setSection] = useState<ViewSection>('all')
  const [view, setView] = useState<LibraryView | null>(null)
  const [jobId, setJobId] = useState<number | null>(null)
  const [theme, setTheme] = useState<Theme>(readTheme)
  const [draft, setDraft] = useState('')
  const [query, setQuery] = useState('')
  const [composing, setComposing] = useState(false)
  const [revision, setRevision] = useState(0)
  const [selection, select] = useState<TrackRow | null>(null)
  const [tagIds, setTagIds] = useState<number[]>([])
  const [selectingTracks, setSelectingTracks] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const search = useRef<HTMLInputElement>(null)
  const focusSearch = useRef(false)

  const [sources, setSources] = useState<SourceEntry[]>([])
  const [activeSource, setActiveSource] = useState<string | null>(null)
  const [selected, setSelected] = useState<ReadonlySet<number>>(new Set())
  const [scanProgress, setScanProgress] = useState<ScanProgress | null>(null)
  const [scanCount, setScanCount] = useState(0)
  const [registering, setRegistering] = useState(false)
  const [registration, setRegistration] = useState<Registration | null>(null)
  const [importError, setImportError] = useState<string | null>(null)
  const [inputError, setInputError] = useState<string | null>(null)
  const importWork = useRef(Promise.resolve())
  const scanSequence = useRef(0)
  const activeScan = useRef<number | null>(null)

  const [playback, setPlayback] = useState<PlaybackState | null>(null)
  const playingId = playback?.track?.id
  const selectedId = selection?.id
  const [nowDetails, setNowDetails] = useState<TrackRow | null>(null)
  const now = nowDetails?.id === playingId ? nowDetails : playback?.track ?? null
  const playing = playback?.playing ?? false
  const [playError, setPlayError] = useState<string | null>(null)
  const [playBusy, setPlayBusy] = useState(false)
  const playerWork = useRef(false)

  useEffect(() => {
    let disposed = false
    let received = false
    const listener = listen<PlaybackState>('playback-state', ({ payload }) => {
      if (!disposed) {
        received = true
        setPlayback(payload)
      }
    })
    void listener.then(async () => {
      const state = await desktop.playbackState()
      if (!disposed && !received) setPlayback(state)
    }).catch(error => {
      if (!disposed) setPlayError(String(error))
    })
    return () => {
      disposed = true
      void listener.then(unlisten => unlisten()).catch(() => {})
    }
  }, [])

  useEffect(() => {
    let current = true
    if (playingId !== undefined) {
      void desktop.details(playingId).then(row => {
        if (current) setNowDetails(row)
      }).catch(() => {})
    }
    return () => { current = false }
  }, [playingId, revision])

  useEffect(() => {
    let current = true
    if (selectedId !== undefined) {
      void desktop.details(selectedId).then(row => {
        if (current && row) select(track => track?.id === selectedId ? { ...row, sourceLocation: track.sourceLocation } : track)
      }).catch(() => {})
    }
    return () => { current = false }
  }, [selectedId, revision])

  const queueScan = useCallback((paths: string[]) => {
    if (!paths.length) return
    setScreen('import')
    setImportError(null)
    setRegistration(null)
    setScanCount(count => count + 1)
    const scanId = ++scanSequence.current
    importWork.current = importWork.current.then(async () => {
      activeScan.current = scanId
      try {
        const result = await desktop.scan([...new Set(paths)], scanId)
        const entries = result.map((source, index) => ({ ...source, key: scanId + '-' + index }))
        const defaults = defaultSelection(entries.flatMap(entry => entry.candidates))
        setSelected(current => new Set([...current, ...defaults]))
        setSources(current => [...current, ...entries])
        if (entries.length) setActiveSource(entries[0].key)
      } catch (error) {
        setImportError('スキャンできませんでした。 ' + String(error))
      } finally {
        activeScan.current = null
        setScanProgress(null)
        setScanCount(count => count - 1)
      }
    })
  }, [])

  useEffect(() => {
    let disposed = false
    const unlisteners: (() => void)[] = []
    const subscriptions = [
      getCurrentWebview().onDragDropEvent(({ payload }) => {
        setDragOver(payload.type === 'enter' || payload.type === 'over')
        if (payload.type === 'drop') queueScan(payload.paths)
      }),
      listen<ScanProgress>('import-scan-progress', ({ payload }) => {
        if (payload.scanId === activeScan.current) setScanProgress(payload)
      }),
    ]
    for (const subscription of subscriptions) {
      void subscription.then(unlisten => {
        if (disposed) unlisten()
        else unlisteners.push(unlisten)
      }).catch(reason => {
        if (!disposed) setInputError('取り込み通知を受け取れませんでした。 ' + String(reason))
      })
    }
    return () => {
      disposed = true
      unlisteners.forEach(unlisten => unlisten())
    }
  }, [queueScan])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem('theme', theme)
  }, [theme])

  useEffect(() => {
    if (composing) return
    const timer = window.setTimeout(() => {
      const next = draft.trim()
      if (next !== query) {
        setQuery(next)
        select(null)
        setTagIds([])
        setSelectingTracks(false)
      }
    }, 140)
    return () => window.clearTimeout(timer)
  }, [draft, composing, query])

  useEffect(() => {
    const shortcut = (event: KeyboardEvent) => {
      if (event.ctrlKey && !event.altKey && !event.isComposing && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        if (search.current) search.current.focus()
        else {
          focusSearch.current = true
          setScreen('library')
        }
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  }, [])

  useEffect(() => {
    if (screen === 'library' && focusSearch.current) {
      focusSearch.current = false
      search.current?.focus()
    }
  }, [screen])

  async function add(directory: boolean) {
    try {
      const paths = await open({ directory, multiple: true, title: directory ? 'フォルダを追加' : 'ファイルを追加' })
      if (paths?.length) queueScan(paths)
    } catch (error) {
      setImportError('入力元を選べませんでした。 ' + String(error))
    }
  }

  function register(ids: number[]) {
    if (!ids.length || registering || scanCount > 0) return
    setRegistering(true)
    setImportError(null)
    setRegistration(null)
    importWork.current = importWork.current.then(async () => {
      try {
        const result = await desktop.register(ids)
        const submitted = new Set(ids)
        const alreadyPresent = new Set(result.alreadyPresentIds)
        setSources(current => current.map(source => ({
          ...source,
          candidates: source.candidates.map(candidate => submitted.has(candidate.id)
            ? { ...candidate, classification: alreadyPresent.has(candidate.id) ? 'identical' : 'registered' } : candidate),
        })))
        setSelected(current => new Set([...current].filter(id => !submitted.has(id))))
        setRegistration(result)
        if (result.registered > 0) setRevision(value => value + 1)
      } catch (error) {
        setImportError('登録できませんでした。入力元を確認してもう一度お試しください。 ' + String(error))
      } finally {
        setRegistering(false)
      }
    })
  }

  function toggleCandidate(candidate: ImportCandidate) {
    setSelected(current => toggleSelection(current, candidate))
  }

  function runPlayer(action: () => Promise<void>) {
    if (playerWork.current) return
    playerWork.current = true
    setPlayBusy(true)
    setPlayError(null)
    void action().catch(error => setPlayError('再生操作を完了できませんでした。 ' + String(error)))
      .finally(() => {
        playerWork.current = false
        setPlayBusy(false)
      })
  }

  function play(track: TrackRow) {
    runPlayer(() => desktop.play(track.id, query, view, track.sourceLocation?.fileId))
  }

  function changeSection(next: ViewSection) {
    if (next === section && view?.kind !== 'album' && view?.kind !== 'artist' && view?.kind !== 'source') return
    setSection(next)
    setView(next === 'recent' || next === 'frequent' ? { kind: next } : null)
    select(null)
    setTagIds([])
    setSelectingTracks(false)
  }

  const scanning = scanCount ? scanProgress
    ? 'スキャン中 ' + (scanProgress.sourceIndex + 1) + ' / ' + scanProgress.sourceCount +
      ' · ' + scanProgress.processed.toLocaleString() + ' 項目'
    : 'スキャン中…' : null

  return <div className="app">
    {screen === 'library' && <header className="topbar">
      <span className="brand"><span className="brand-icon" aria-hidden="true"><i /><i /><i /><i /><i /></span>{product.displayName}</span>
      <label className="search">
        <span className="search-icon" aria-hidden="true" />
        <input ref={search} type="search" data-testid="library-search" aria-label="曲を検索" value={draft}
          placeholder="曲・アーティスト・アルバムを検索"
          onChange={event => setDraft(event.currentTarget.value)}
          onCompositionStart={() => setComposing(true)}
          onCompositionEnd={event => {
            setDraft(event.currentTarget.value)
            setComposing(false)
          }} />
        <kbd>Ctrl K</kbd>
      </label>
      <div className="spacer" />
      <span className="top-hint muted">ファイル・フォルダ・ZIP はどこにでもドロップできます</span>
      {scanCount > 0 && <button onClick={() => setScreen('import')}><i className="dot" /> {scanning}</button>}
      <select aria-label="テーマ" value={theme} onChange={event => setTheme(event.currentTarget.value as Theme)}>
        <option value="system">システムに従う</option><option value="light">ライト</option><option value="dark">ダーク</option>
      </select>
    </header>}
    <div hidden={screen === 'import'} className="workspace">
      <nav className="rail panel" aria-label="作業">
        <button data-testid="nav-library" className={screen === 'library' ? 'selected' : undefined} aria-current={screen === 'library' ? 'page' : undefined} onClick={() => { if (screen === 'library') setDraft(''); setScreen('library') }}><span>♪</span>ライブラリ</button>
        <button data-testid="nav-now-playing" className={screen === 'now' ? 'selected' : undefined}
          aria-current={screen === 'now' ? 'page' : undefined} onClick={() => setScreen('now')}><span>◉</span>再生中</button>
        <button data-testid="nav-import" onClick={() => setScreen('import')}><span>⇣</span>取り込み</button>
        <button data-testid="nav-tags" className={screen === 'tags' ? 'selected' : ''}
          aria-current={screen === 'tags' ? 'page' : undefined} disabled={selectingTracks} onClick={() => setScreen('tags')}><span>⌗</span>タグと画像</button>
        {futureSections.map(([glyph, label]) => <button key={label} disabled><span>{glyph}</span>{label}</button>)}
        <button data-testid="nav-jobs" className={screen === 'jobs' ? 'selected' : undefined} aria-current={screen === 'jobs' ? 'page' : undefined} onClick={() => { setJobId(null); setScreen('jobs') }}><span>≡</span>処理</button>
      </nav>
      <div className="library-workspace" hidden={screen !== 'library'}>
        <Library
          query={query} selectedIds={tagIds} selectIds={setTagIds}
          section={section} view={view} changeSection={changeSection} chooseView={setView}
          revision={revision} historyRevision={playback?.historyRevision ?? 0}
          selecting={setSelectingTracks} selection={selection} select={select}
          playingId={playing ? now?.id ?? null : null} play={play} enqueue={track => runPlayer(() => desktop.enqueue(track.id))}
          openImport={() => setScreen('import')} clearSearch={() => setDraft('')}
          visible={screen === 'library'} openJobs={id => { setJobId(id); setScreen('jobs') }}
          playDerived={id => runPlayer(() => extraction.play(id))}
        />
      </div>
      <div className="tags-workspace" hidden={screen !== 'tags'}>
        <Tags ids={tagIds} active={screen === 'tags'} revision={revision} changed={() => setRevision(value => value + 1)} />
      </div>
      {screen === 'jobs' && <JobsScreen initialId={jobId} />}
      {screen === 'now' && <NowPlaying state={playback} track={now} revision={revision} busy={playBusy}
        remove={id => runPlayer(() => desktop.remove(id))}
        move={(id, earlier) => runPlayer(() => desktop.moveQueued(id, earlier))} />}
    </div>
    {screen === 'import' && <ImportScreen
      sources={sources} activeKey={activeSource} onSource={setActiveSource} selected={selected} toggle={toggleCandidate}
      busy={scanCount > 0 || registering} scanning={scanning} result={registration} error={importError ?? inputError}
      add={directory => { void add(directory) }} register={register} close={() => setScreen('library')}
    />}
    {screen === 'library' && inputError && <div className="notice error" role="alert">{inputError}</div>}
    {(playError || playback?.error) && <div className="notice error" role="alert">
      {playError ?? ('再生できません: ' + playback?.error)}
    </div>}
    {screen !== 'import' && <Transport
      state={playback && { ...playback, track: now }}
      revision={revision}
      busy={playBusy} hasSelection={selection !== null}
      toggle={() => {
        if (playing) runPlayer(desktop.pause)
        else if (now) runPlayer(desktop.resume)
        else if (selection) play(selection)
      }}
      previous={() => runPlayer(desktop.previous)}
      next={() => runPlayer(desktop.next)}
      seek={value => runPlayer(() => desktop.seek(value))}
      volume={value => void desktop.volume(value).catch(error => setPlayError(String(error)))}
      remove={id => runPlayer(() => desktop.remove(id))}
    />}
    <TesterTools />
    {dragOver && <div className="drop-overlay">ドロップして取り込み</div>}
  </div>
}
