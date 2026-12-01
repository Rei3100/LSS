import { Virtualizer } from '@tanstack/react-virtual'
import { describe, expect, it } from 'vitest'
import { PAGE_SIZE, trackWindowOptions, windowOffsets } from './trackWindow'

function virtualWindow(offset: number, count = 12_000) {
  const virtual = new Virtualizer<HTMLDivElement, HTMLDivElement>({
    ...trackWindowOptions,
    count,
    initialOffset: offset,
    initialRect: { width: 850, height: 330 },
    getScrollElement: () => null,
    scrollToFn: () => {},
    observeElementRect: () => {},
    observeElementOffset: () => {},
  })
  return virtual.getVirtualItems()
}

describe('virtual library rows', () => {
  it('renders a small window at the start of a large library', () => {
    const items = virtualWindow(0)
    expect(items[0].index).toBe(0)
    expect(items.length).toBeLessThan(30)
    expect(windowOffsets(items)).toEqual([0])
  })

  it('requests only the pages crossed by the window and its overscan', () => {
    const items = virtualWindow(63 * 30 + 30)
    expect(items.some(item => item.index === 63)).toBe(true)
    expect(items.some(item => item.index === 64)).toBe(true)
    expect(items.length).toBeLessThan(30)
    expect(windowOffsets(items)).toEqual([0, PAGE_SIZE])
  })

  it('ends at the final row and returns no window for an empty library', () => {
    const last = virtualWindow(12_000 * 30 - 300)
    expect(last.at(-1)?.index).toBe(11_999)
    expect(windowOffsets(last)).toEqual([11_968])
    expect(windowOffsets(virtualWindow(0, 0))).toEqual([])
  })
})
