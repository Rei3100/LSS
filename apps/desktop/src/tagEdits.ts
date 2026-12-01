export interface TagSnapshot {
  id: number
  title: string
  observed: Record<string, string[]>
  overrides: Record<string, string[]>
  encodings: Record<string, { index: number; original: string; shiftJis: string }[]>
}

export type Edit = { kind: 'replace'; values: string[]; explicit?: boolean } | { kind: 'delete' } | { kind: 'reset' }
export type TagChange = { id: number; field: string; before: string[] | null; after: string[] | null }

export const valuesOf = (track: TagSnapshot, field: string) =>
  track.overrides[field] ?? track.observed[field] ?? []

const equal = (a: string[], b: string[]) => a.length === b.length && a.every((value, i) => value === b[i])

export function selectionValue(tracks: TagSnapshot[], field: string) {
  const distinct = [...new Map(tracks.map(track => {
    const values = valuesOf(track, field)
    return [JSON.stringify(values), values] as const
  })).values()]
  return {
    kind: distinct.length > 1 ? 'mixed' : distinct[0]?.length ? 'same' : 'empty',
    distinct,
  } as const
}

export type EncodingSelections = Record<number, Record<string, Record<number, string>>>

export function encodingEdits(tracks: TagSnapshot[], selections: EncodingSelections) {
  const byTrack: Record<number, Record<string, Edit>> = {}
  for (const track of tracks) {
    const fields = selections[track.id]
    if (!fields) continue
    byTrack[track.id] = Object.fromEntries(Object.entries(fields).map(([field, choices]) => {
      const current = valuesOf(track, field)
      const values = current.map((value, index) => choices[index] ?? value)
      for (const [index, value] of Object.entries(choices)) {
        if (Number(index) >= current.length) values.push(value)
      }
      return [field, { kind: 'replace', values, explicit: true }]
    }))
  }
  return byTrack
}

export function tagDifferences(tracks: TagSnapshot[], edits: Record<string, Edit>,
  individual: Record<number, Record<string, Edit>>) {
  return tracks.flatMap(track => Object.entries({ ...edits, ...individual[track.id] }).flatMap(([field, edit]) => {
    const before = track.overrides[field] ?? null
    const oldValues = valuesOf(track, field)
    const after = edit.kind === 'reset' ? null : edit.kind === 'delete' ? [] : edit.values
    const newValues = after ?? track.observed[field] ?? []
    // A reset can remove an override even if its value already matches the observation.
    if (after === null) {
      if (before === null) return []
    } else if (edit.kind === 'replace' && edit.explicit) {
      if (before !== null && equal(before, after)) return []
    } else if (equal(oldValues, newValues)) return []
    return [{ id: track.id, title: track.title, field, before, after, oldValues, newValues }]
  }))
}

export const showValues = (values: string[]) => values.length ? values.join(' / ') : '（空）'
