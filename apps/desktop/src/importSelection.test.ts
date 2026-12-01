import { describe, expect, it } from 'vitest'
import type { ImportCandidate } from './api'
import { defaultSelection, selectedIds, toggleSelection } from './importSelection'

const [fresh, sameName, identical, unreadable, registered, nextSource] = [
  { id: 0, classification: 'new' },
  { id: 1, classification: 'same_name' },
  { id: 2, classification: 'identical' },
  { id: 3, classification: 'unreadable' },
  { id: 4, classification: 'registered' },
  { id: 5, classification: 'new' },
] satisfies Pick<ImportCandidate, 'id' | 'classification'>[]

describe('import selection', () => {
  it('selects new items by default and leaves same-name matches for review', () => {
    expect(defaultSelection([fresh, sameName, identical, unreadable, registered])).toEqual([0])
  })

  it('toggles an explicitly reviewed item without altering selections in other sources', () => {
    const original = new Set([fresh.id, nextSource.id])
    const updated = toggleSelection(original, sameName)
    expect(updated).toEqual(new Set([0, 5, 1]))
    expect(toggleSelection(updated, sameName)).toEqual(original)
    expect(original).toEqual(new Set([0, 5]))
  })

  it('rejects non-registerable candidates and stale IDs in the payload', () => {
    const selected = new Set([0, 1, 2, 3, 4, 5, 900])
    for (const candidate of [identical, unreadable, registered]) {
      expect(toggleSelection(selected, candidate)).toBe(selected)
    }
    expect(selectedIds([fresh, sameName, identical, unreadable, registered, nextSource], selected))
      .toEqual([0, 1, 5])
  })
})
