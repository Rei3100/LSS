import type { Listen } from './api'

export function listeningTime(value: number | null): string {
  return value === null ? '記録なし' : new Date(value).toLocaleString('ja-JP')
}

const outcomes = {
  playing: '再生中',
  ended: '最後まで再生',
  skipped: '途中でスキップ',
  interrupted: '途中で終了',
}

export function listeningStatus(entry: Pick<Listen, 'counted' | 'outcome'>): string {
  return outcomes[entry.outcome] + (entry.counted ? ' · 1 回と数えた' : '')
}

export function queueMovement(index: number, total: number) {
  return { earlier: index > 0, later: index + 1 < total }
}
