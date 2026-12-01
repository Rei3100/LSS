import { invoke } from '@tauri-apps/api/core'

export type JobState = 'queued' | 'running' | 'stop_requested' | 'stopped' | 'resumable' | 'failed' | 'completed'

export interface JobEvent {
  at: number
  phase: string
  details: {
    provider?: string
    waiting_for_gpu?: boolean
    completed_bytes?: number
    total_bytes?: number
    completed_blocks?: number
    total_blocks?: number
  } | null
}

export interface Job {
  id: number
  trackId: number
  title: string
  request: string
  state: JobState
  input: string
  archiveEntry: string | null
  rangeStart: number | null
  rangeEnd: number | null
  outputDir: string
  createdAt: number
  startedAt: number | null
  finishedAt: number | null
  reason: string | null
  method: { recipe_id?: string, engines_used?: { models?: Record<string, unknown> } } | null
  events: JobEvent[]
}

export interface ExtractionResult {
  id: number
  label: string
  status: 'done' | 'none' | 'held' | 'unsupported'
  details?: { reason?: string }
}

export const extraction = {
  submit: (trackId: number, request: string) => invoke<number>('submit_extraction', { trackId, request }),
  queue: () => invoke<{ paused: boolean, jobs: Job[] }>('extraction_queue'),
  pause: (paused: boolean) => invoke<void>('set_extraction_paused', { paused }),
  cancel: (id: number) => invoke<void>('cancel_extraction', { id }),
  retry: (id: number) => invoke<void>('retry_extraction', { id }),
  results: (trackId: number) => invoke<ExtractionResult[]>('extraction_results', { trackId }),
  play: (id: number) => invoke<void>('play_extraction', { id }),
}

export function poll<T>(read: () => Promise<T>, success: (value: T) => void, failure: (reason: string) => void) {
  let active = true
  let timer: ReturnType<typeof setTimeout>
  async function tick() {
    try {
      const value = await read()
      if (active) success(value)
    } catch (reason) {
      if (active) failure(String(reason))
    } finally {
      if (active) timer = setTimeout(tick, 1000)
    }
  }
  void tick()
  return () => {
    active = false
    clearTimeout(timer)
  }
}
