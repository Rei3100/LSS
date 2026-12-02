import { expect, it } from 'vitest'
import { regionBounds } from './Regions'

it('preserves integer sample bounds and rejects invalid region inputs', () => {
  expect(regionBounds('8357', '10003', 10003)).toEqual({ startSample: 8357, endSample: 10003 })
  for (const [start, end] of [['', '10'], ['1.5', '10'], ['-1', '10'], ['0', '1e2'], ['10', '10'], ['11', '10'], ['0', '101']]) {
    expect(regionBounds(start, end, 100)).toBeNull()
  }
  expect(regionBounds('0', '9007199254740992', 9007199254740994)).toBeNull()
})
