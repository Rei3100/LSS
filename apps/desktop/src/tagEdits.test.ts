import { describe, expect, it } from 'vitest'
import { encodingEdits, selectionValue, showValues, tagDifferences, type TagSnapshot } from './tagEdits'

function track(id: number, observed: string[], override?: string[]): TagSnapshot {
  return {
    id, title: 'Track ' + id, observed: { title: observed },
    overrides: override === undefined ? {} : { title: override }, encodings: {},
  }
}

describe('tag editing', () => {
  it('distinguishes shared, mixed and empty effective values', () => {
    expect(selectionValue([track(1, ['old'], ['same']), track(2, ['same'])], 'title'))
      .toEqual({ kind: 'same', distinct: [['same']] })
    expect(selectionValue([track(1, ['old'], []), track(2, ['same'])], 'title'))
      .toEqual({ kind: 'mixed', distinct: [[], ['same']] })
    expect(selectionValue([track(1, ['old'], [])], 'title').kind).toBe('empty')
  })

  it('shows each changed track and preserves a deliberate deletion in the save payload', () => {
    const rows = tagDifferences([track(1, ['first']), track(2, ['second'], []), track(3, ['third'])],
      { title: { kind: 'delete' } }, { 3: { title: { kind: 'replace', values: ['fixed', 'alternate'] } } })
    expect(rows.map(row => [row.id, showValues(row.oldValues), showValues(row.newValues), row.after]))
      .toEqual([[1, 'first', '（空）', []], [3, 'third', 'fixed / alternate', ['fixed', 'alternate']]])
  })

  it('previews resetting to observations even when the text is unchanged', () => {
    const rows = tagDifferences([track(1, ['old'], []), track(2, ['same'], ['same']), track(3, ['keep'])],
      { title: { kind: 'reset' } }, {})
    expect(rows.map(({ id, before, after, newValues }) => ({ id, before, after, newValues })))
      .toEqual([
        { id: 1, before: [], after: null, newValues: ['old'] },
        { id: 2, before: ['same'], after: null, newValues: ['same'] },
      ])
  })
  it('saves an explicitly selected encoding even when it already matches the observation', () => {
    const observed = ['日本語']
    const rows = tagDifferences([track(1, observed)], {}, {
      1: { title: { kind: 'replace', explicit: true, values: observed } },
    })
    expect(rows).toMatchObject([{ id: 1, before: null, after: observed, oldValues: observed, newValues: observed }])
  })
  it('keeps unmatched encoding choices in observation order without discarding other corrections', () => {
    const tracks = [track(1, ['old', 'first', 'second'], ['corrected'])]
    const individual = encodingEdits(tracks, { 1: { title: { 2: 'decoded second', 1: 'decoded first' } } })
    expect(tagDifferences(tracks, {}, individual)[0].newValues)
      .toEqual(['corrected', 'decoded first', 'decoded second'])
  })
})
