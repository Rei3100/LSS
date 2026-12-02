import { useEffect, useRef, useState } from 'react'
import { useVirtualizer } from '@tanstack/react-virtual'
import { desktop, type LibraryGroup, type LibraryView, type SourceGroup } from './api'
import { Cover } from './Listening'
import { PAGE_SIZE, pageOffset, windowOffsets } from './trackWindow'

export function SourceGroups({ choose }: { choose: (view: LibraryView) => void }) {
  const [groups, setGroups] = useState<SourceGroup[] | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (error) return
    let current = true
    void desktop.sourceGroups().then(rows => {
      if (current) setGroups(rows)
    }).catch(reason => {
      if (current) setError(String(reason))
    })
    return () => { current = false }
  }, [error])

  return <main className="library" data-testid="source-groups">
    <div className="heading"><h1>取り込み元</h1></div>
    {error && <div className="notice error" role="alert">取り込み元を取得できませんでした。{error} <button onClick={() => setError(null)}>再試行</button></div>}
    <div className="table-scroll group-scroll">
      {groups === null && !error && <div className="empty" role="status">読み込み中…</div>}
      {groups?.length === 0 && <div className="empty">登録したフォルダや ZIP はありません。</div>}
      {groups?.map(group => <div className="group-row" key={group.id}>
        <button className="library-group" title={group.path}
          onClick={() => choose({ kind: 'source', groupId: group.id, path: group.path })}>
          <span className="truncate">{group.path}</span>
          <span className="muted">{group.kind === 'archive' ? 'ZIP' : 'フォルダ'}</span>
        </button>
      </div>)}
    </div>
  </main>
}

export function LibraryGroups({ albums, query, revision, choose }: {
  albums: boolean
  query: string
  revision: number
  choose: (view: LibraryView) => void
}) {
  const scroll = useRef<HTMLDivElement>(null)
  const fetching = useRef(new Set<number>())
  const [pages, setPages] = useState(new Map<number, LibraryGroup[]>())
  const [total, setTotal] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const columns = albums ? 3 : 1
  const virtual = useVirtualizer({
    count: Math.ceil((total ?? 0) / columns),
    getScrollElement: () => scroll.current,
    estimateSize: () => albums ? 194 : 38,
    overscan: 2,
  })
  const items = virtual.getVirtualItems()
  const offsets = (total === null ? [0] : windowOffsets(items.flatMap(item =>
    Array.from({ length: columns }, (_, col) => ({ index: item.index * columns + col }))
      .filter(({ index }) => index < total)))).join(',')

  useEffect(() => {
    if (!offsets || error) return
    for (const offset of offsets.split(',').map(Number)) {
      if (pages.has(offset) || fetching.current.has(offset)) continue
      fetching.current.add(offset)
      void desktop.groups(albums, query, offset, PAGE_SIZE).then(page => {
        setTotal(page.total)
        setPages(previous => {
          const next = new Map(previous).set(offset, page.rows)
          if (next.size > 8) {
            const visible = new Set(virtual.getVirtualItems().flatMap(item =>
              Array.from({ length: columns }, (_, col) => pageOffset(item.index * columns + col))))
            const oldest = [...next.keys()].find(key => !visible.has(key))
            if (oldest !== undefined) next.delete(oldest)
          }
          return next
        })
      }).catch(reason => setError(String(reason))).finally(() => fetching.current.delete(offset))
    }
  }, [albums, columns, error, offsets, pages, query, virtual])

  const heading = albums ? 'アルバム' : 'アーティスト'
  return <main className="library" data-testid={albums ? 'album-view' : 'artist-view'}>
    <div className="heading"><h1>{heading}</h1>{total !== null && <span className="muted">{total.toLocaleString()} 件</span>}</div>
    {error && <div className="notice error" role="alert">一覧を取得できませんでした。{error} <button onClick={() => setError(null)}>再試行</button></div>}
    <div className="table-scroll group-scroll" ref={scroll}>
      {total === null && !error && <div className="empty" role="status">読み込み中…</div>}
      {total === 0 && <div className="empty">表示する項目がありません。</div>}
      <div className="track-spacer" style={{ height: virtual.getTotalSize() }}>
        {items.map(item => <div className={'virtual-row group-row' + (albums ? ' album-row' : '')} key={item.key}
          style={{ height: item.size, transform: 'translateY(' + item.start + 'px)' }}>
          {Array.from({ length: columns }, (_, col) => {
            const index = item.index * columns + col
            const group = pages.get(pageOffset(index))?.[index % PAGE_SIZE]
            if (!group) return null
            return <button key={index} className="library-group" data-testid={albums ? 'album-card' : 'artist-row'}
              onClick={() => choose(albums
                ? { kind: 'album', artist: group.artist, album: group.album }
                : { kind: 'artist', artist: group.artist })}>
              {albums && <Cover trackId={group.artworkTrackId} revision={revision} />}
              <strong className="truncate">{albums ? group.album ?? 'アルバム不明' : group.artist ?? 'アーティスト不明'}</strong>
              {albums && <span className="muted truncate">{group.artist ?? 'アーティスト不明'}</span>}
              <span className="muted">{group.count.toLocaleString()} 曲</span>
            </button>
          })}
        </div>)}
      </div>
    </div>
  </main>
}
