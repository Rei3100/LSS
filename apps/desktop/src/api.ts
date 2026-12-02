import { invoke } from '@tauri-apps/api/core'

export interface TrackRow {
  id: number
  extractionOnly: boolean
  title: string
  artist: string | null
  album: string | null
  codec: string
  sampleRate: number | null
  bitDepth: number | null
  durationMs: number | null
  sourceLocation?: SourceLocation
}

interface SourceLocation {
  fileId: number
  path: string
  archiveEntry: string | null
  archiveIndex: number | null
  subFolder: string | null
  size: number
}

export interface TrackDetails extends TrackRow {
  fileId: number
  recordingId: number | null
  releaseId: number | null
  path: string
  archiveEntry: string | null
  size: number
  channels: number | null
  durationSamples: number | null
}

export interface SavedRegion {
  id: number
  contentId: number
  sampleRate: number
  startSample: number
  endSample: number
}

export interface TrackPage {
  total: number
  rows: TrackRow[]
}

export type LibraryView =
  | { kind: 'album'; artist: string | null; album: string | null }
  | { kind: 'artist'; artist: string | null }
  | { kind: 'source'; groupId: number; path: string }
  | { kind: 'recent' | 'frequent' }

export interface SourceGroup {
  id: number
  path: string
  kind: 'folder' | 'archive'
}

export interface LibraryGroup {
  artist: string | null
  album: string | null
  count: number
  artworkTrackId: number | null
}

export interface Listen {
  id: number
  startedAtMs: number
  listenedMs: number
  counted: boolean
  outcome: 'playing' | 'ended' | 'skipped' | 'interrupted'
}

export interface ListeningSummary {
  count: number
  lastAtMs: number | null
  recent: Listen[]
}

export type Classification = 'new' | 'identical' | 'same_name' | 'unreadable' | 'registered'

export interface ImportCandidate {
  id: number
  title: string
  path: string
  classification: Classification
  reason: string | null
  codec: string | null
  sampleRate: number | null
  bitDepth: number | null
  durationMs: number | null
}

export interface ImportSource {
  name: string
  path: string
  kind: 'file' | 'folder' | 'archive'
  candidates: ImportCandidate[]
}

export interface ScanProgress {
  scanId: number
  sourceIndex: number
  sourceCount: number
  processed: number
  finished: boolean
}

export interface Registration {
  registered: number
  alreadyPresent: number
  alreadyPresentIds: number[]
}

export interface PlaybackState {
  track: TrackRow | null
  playing: boolean
  positionMs: number
  hasPrevious: boolean
  upcoming: number
  queueRevision: number
  volume: number
  outputRate: number | null
  outputChannels: number | null
  outputEncoding: string | null
  historyRevision: number
  underruns: number
  error: string | null
}

export const desktop = {
  trackIds: (query: string, offset: number, limit: number) => invoke<number[]>('library_track_ids', { query, offset, limit }),
  page: (query: string, offset: number, limit: number) => query
    ? invoke<TrackPage>('search_tracks', { query, offset, limit })
    : invoke<TrackPage>('list_tracks', { offset, limit }),
  details: (trackId: number) => invoke<TrackDetails | null>('get_track_details', { trackId }),
  listRegions: (trackId: number) => invoke<SavedRegion[]>('list_regions', { trackId }),
  saveRegion: (trackId: number, startSample: number, endSample: number) =>
    invoke<SavedRegion>('save_region', { trackId, startSample, endSample }),
  playRegion: (trackId: number, regionId: number) => invoke<void>('play_region', { trackId, regionId }),
  scan: (paths: string[], scanId: number) => invoke<ImportSource[]>('scan_paths', { paths, scanId }),
  register: (ids: number[]) => invoke<Registration>('register_candidates', { ids }),
  play: (trackId: number, query: string, view: LibraryView | null = null, locationId?: number) =>
    invoke<void>('play_view', { trackId, query, view, locationId }),
  viewPage: (view: LibraryView, query: string, offset: number, limit: number) =>
    view.kind === 'source' ? invoke<TrackPage>('source_group_tracks', { groupId: view.groupId, query, offset, limit })
      : invoke<TrackPage>('library_view_page', { view, query, offset, limit }),
  sourceGroups: () => invoke<SourceGroup[]>('list_source_groups'),
  groups: (albums: boolean, query: string, offset: number, limit: number) =>
    invoke<{ total: number; rows: LibraryGroup[] }>('library_groups', { albums, query, offset, limit }),
  history: (trackId: number) => invoke<ListeningSummary>('listening_history', { trackId }),
  cover: (trackId: number) => invoke<string | null>('cover_thumbnail', { trackId }),
  upcomingPage: (offset: number, limit: number) => invoke<TrackRow[]>('upcoming_page', { offset, limit }),
  moveQueued: (trackId: number, earlier: boolean) => invoke<void>('move_queued_track', { trackId, earlier }),
  playbackState: () => invoke<PlaybackState>('playback_state'),
  resume: () => invoke<void>('resume_player'),
  previous: () => invoke<void>('previous_track'),
  next: () => invoke<void>('next_track'),
  volume: (volume: number) => invoke<void>('set_volume', { volume }),
  enqueue: (trackId: number) => invoke<void>('enqueue_track', { trackId }),
  remove: (trackId: number) => invoke<void>('remove_queued_track', { trackId }),
  queuePreview: () => invoke<TrackRow[]>('queue_preview'),
  pause: () => invoke<void>('pause_player'),
  seek: (positionMs: number) => invoke<void>('seek_player', { positionMs }),
}
