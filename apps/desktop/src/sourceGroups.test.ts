import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { expect, it, vi } from 'vitest'
import { invoke } from '@tauri-apps/api/core'
import { desktop, type LibraryView } from './api'
import { Library } from './Library'

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }))

it('opens source groups from the library and uses the track list for a selected source', () => {
  const noop = () => {}
  const props = {
    section: 'source' as const, query: '', selectedIds: [], selectIds: noop, selecting: noop,
    selection: null, select: noop, playingId: null, play: noop, enqueue: noop,
    openImport: noop, clearSearch: noop, visible: true, openJobs: noop, playDerived: noop,
    changeSection: noop, chooseView: noop, revision: 0, historyRevision: 0,
  }
  const groups = renderToStaticMarkup(createElement(Library, { ...props, view: null }))
  expect(groups).toContain('data-testid="source-groups"')
  const tracks = renderToStaticMarkup(createElement(Library, {
    ...props, view: { kind: 'source', groupId: 7, path: 'C:/music/album.zip' },
  }))
  expect(tracks).toContain('data-testid="library-track-grid"')
  expect(tracks).toContain('data-testid="library-back-to-groups"')
  expect(tracks).toContain('C:/music/album.zip')
})

it('queries the selected source and plays the selected location', async () => {
  const view: LibraryView = { kind: 'source', groupId: 7, path: 'C:/music/album.zip' }
  await desktop.sourceGroups()
  expect(invoke).toHaveBeenLastCalledWith('list_source_groups')
  await desktop.viewPage(view, 'song', 128, 128)
  expect(invoke).toHaveBeenLastCalledWith('source_group_tracks', { groupId: 7, query: 'song', offset: 128, limit: 128 })
  await desktop.play(10, 'song', view, 42)
  expect(invoke).toHaveBeenLastCalledWith('play_view', { trackId: 10, query: 'song', view, locationId: 42 })
})
