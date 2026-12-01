import { useState } from 'react'
import type { Classification, ImportCandidate, ImportSource, Registration } from './api'
import { audioFormat, duration } from './format'
import { canRegister, selectedIds } from './importSelection'

export type SourceEntry = ImportSource & { key: string }
type Filter = 'all' | 'same_name' | 'identical' | 'unreadable'

const labels: Record<Classification, string> = {
  new: '新規',
  identical: '同じファイルが登録済み',
  same_name: '同名で内容が異なる',
  unreadable: '読み取れない',
  registered: '登録済み',
}
const kinds = { file: 'ファイル', folder: 'フォルダ', archive: 'ZIP' }
const columns = ['登録', '候補の曲', '元の場所', '長さ', '形式', '判断できたこと']
const filters: [Filter, string][] = [
  ['all', 'すべて'], ['same_name', '判断待ち'], ['identical', '登録済みと同じ'], ['unreadable', '読み取れない'],
]

interface ImportProps {
  sources: SourceEntry[]
  activeKey: string | null
  onSource: (key: string) => void
  selected: ReadonlySet<number>
  toggle: (candidate: ImportCandidate) => void
  busy: boolean
  scanning: string | null
  result: Registration | null
  error: string | null
  add: (directory: boolean) => void
  register: (ids: number[]) => void
  close: () => void
}

export function ImportScreen(props: ImportProps) {
  const { sources, activeKey, onSource, selected, toggle, busy, scanning, result, error, add, register, close } = props
  const [filter, setFilter] = useState<Filter>('all')
  const all = sources.flatMap(source => source.candidates)
  const source = sources.find(source => source.key === activeKey) ?? sources[0]
  const candidates = source?.candidates ?? []
  const visible = filter === 'all' ? candidates : candidates.filter(candidate => candidate.classification === filter)
  const checked = selectedIds(all, selected)
  const unreadable = all.filter(candidate => candidate.classification === 'unreadable').length
  const pending = all.filter(candidate => candidate.classification === 'same_name' && !selected.has(candidate.id)).length

  return <>
    <header className="topbar import-topbar">
      <button onClick={close}>‹ ライブラリ</button>
      <strong>取り込み</strong>
      <span className="muted" role="status">{scanning ?? (sources.length
        ? sources.length + ' 件の入力元から ' + all.length.toLocaleString() + ' 項目を見つけました'
        : 'ファイル・フォルダ・ZIP を追加できます')}</span>
      <div className="spacer" />
      <button onClick={() => add(false)}>ファイルを追加</button>
      <button onClick={() => add(true)}>フォルダを追加</button>
    </header>
    <div className="workspace import-workspace">
      <aside className="sources panel" aria-label="入力元">
        <div className="section-label">入力元</div>
        {sources.map(entry => <button
          key={entry.key}
          onClick={() => { onSource(entry.key); setFilter('all') }}
          aria-current={source?.key === entry.key}
          className={'source' + (source?.key === entry.key ? ' selected' : '')}
          title={entry.path}
        >
          <strong className="truncate">{entry.name}</strong>
          <small>{kinds[entry.kind]} · {entry.candidates.length.toLocaleString()} 項目</small>
        </button>)}
        <div className="drop-hint">ここへドロップしても追加できます</div>
      </aside>
      <main className="import-main">
        <div className="heading">
          <h1 className="truncate" title={source?.path}>{source?.name ?? '入力元を追加'}</h1>
          {source && <span className="muted">{kinds[source.kind]}</span>}
          <div className="spacer" />
          <div className="filters" role="group" aria-label="絞り込み">
            {filters.map(([id, label]) => <button
              key={id} aria-pressed={filter === id} disabled={!source} onClick={() => setFilter(id)}
            >{label} <small>{id === 'all' ? candidates.length : candidates.filter(c => c.classification === id).length}</small></button>)}
          </div>
        </div>
        {source && <div className="source-summary">
          <div className="section-label">元の場所</div>
          <div className="truncate" title={source.path}>{source.path}</div>
        </div>}
        {error && <div className="notice error" role="alert">{error}</div>}
        {result && <div className="notice" role="status">
          {result.registered} 項目を登録しました。{result.alreadyPresent > 0 && '同じファイルが登録済み ' + result.alreadyPresent + ' 項目。'}
        </div>}
        <div className="table-scroll" role="table" aria-label="見つかった項目">
          <div role="row" className="import-line table-header">
            {columns.map(column => <span key={column} role="columnheader">{column}</span>)}
          </div>
          {visible.length === 0 && <div className="empty">
            {source ? '表示する項目がありません。' : '取り込みたいファイル・フォルダ・ZIP をここにドロップできます。'}
          </div>}
          {visible.map(candidate => <div role="row" className="import-line candidate" key={candidate.id}>
            <span role="cell"><input
              type="checkbox" aria-label={candidate.title + ' を登録する'}
              checked={selected.has(candidate.id) && canRegister(candidate)}
              disabled={busy || !canRegister(candidate)} onChange={() => toggle(candidate)}
            /></span>
            <span role="cell" className="track-title truncate" title={candidate.title}>{candidate.title}</span>
            <span role="cell" className="muted truncate format" title={candidate.path}>{candidate.path}</span>
            <span role="cell" className="secondary">{duration(candidate.durationMs)}</span>
            <span role="cell" className="secondary truncate format">{audioFormat(candidate)}</span>
            <span role="cell" className="verdict" title={candidate.reason ?? undefined}>
              <i className={'dot ' + candidate.classification} />{labels[candidate.classification]}
            </span>
          </div>)}
        </div>
      </main>
      <aside className="registration panel" aria-label="登録の方法">
        <div>
          <div className="section-label">登録の方法</div>
          <div className="mode selected">
            <strong>元の場所を参照</strong>
            <span className="secondary">ファイルは元の場所に置いたまま登録します。</span>
          </div>
        </div>
        <dl className="registration-counts">
          <dt>見つかった項目</dt><dd>{all.length.toLocaleString()}</dd>
          <dt>登録する項目</dt><dd>{checked.length.toLocaleString()}</dd>
          <dt>判断待ち</dt><dd className="warning">{pending.toLocaleString()}</dd>
          <dt>読み取れない</dt><dd className="error">{unreadable.toLocaleString()}</dd>
        </dl>
        <div className="detail-card secondary">原本は変更しません。</div>
        <div className="spacer" />
        <button className="primary register" disabled={busy || !checked.length} onClick={() => register(checked)}>
          {checked.length.toLocaleString()} 項目を登録
        </button>
        <button onClick={close}>{pending || checked.length ? '判断待ちを残して閉じる' : '閉じる'}</button>
      </aside>
    </div>
  </>
}
