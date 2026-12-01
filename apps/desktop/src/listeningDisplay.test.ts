import { describe, expect, it } from 'vitest'
import { listeningStatus, listeningTime, queueMovement } from './listeningDisplay'

describe('listening and queue display', () => {
  it('keeps skipping and counting visible independently', () => {
    expect(listeningStatus({ outcome: 'skipped', counted: false })).toBe('途中でスキップ')
    expect(listeningStatus({ outcome: 'skipped', counted: true })).toBe('途中でスキップ · 1 回と数えた')
    expect(listeningTime(null)).toBe('記録なし')
    expect(listeningTime(0)).toBe(new Date(0).toLocaleString('ja-JP'))
  })

  it('allows moving across page boundaries but stops at either end', () => {
    expect(queueMovement(0, 1)).toEqual({ earlier: false, later: false })
    expect(queueMovement(0, 65)).toEqual({ earlier: false, later: true })
    expect(queueMovement(63, 65)).toEqual({ earlier: true, later: true })
    expect(queueMovement(64, 65)).toEqual({ earlier: true, later: false })
  })
})
