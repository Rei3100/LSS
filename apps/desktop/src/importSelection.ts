import type { ImportCandidate } from './api'

type Choice = Pick<ImportCandidate, 'id' | 'classification'>

export function canRegister(candidate: Choice): boolean {
  return candidate.classification === 'new' || candidate.classification === 'same_name'
}

export function defaultSelection(candidates: readonly Choice[]): number[] {
  return candidates.filter(candidate => candidate.classification === 'new').map(candidate => candidate.id)
}

export function toggleSelection(selected: ReadonlySet<number>, candidate: Choice): ReadonlySet<number> {
  if (!canRegister(candidate)) return selected
  const next = new Set(selected)
  if (next.has(candidate.id)) next.delete(candidate.id)
  else next.add(candidate.id)
  return next
}

export function selectedIds(candidates: readonly Choice[], selected: ReadonlySet<number>): number[] {
  return candidates.filter(candidate => canRegister(candidate) && selected.has(candidate.id)).map(candidate => candidate.id)
}
