import { describe, expect, it } from 'vitest'

// Japanese text written through a non-UTF-8 path turns into runs of '?'.
const sources = import.meta.glob<string>(['./*.ts', './*.tsx', './*.css', '!./*.test.ts'],
  { query: '?raw', import: 'default', eager: true })

describe('source text', () => {
  it('contains no characters lost to an encoding conversion', () => {
    expect(Object.keys(sources).length).toBeGreaterThan(5)
    const lost = Object.entries(sources).flatMap(([name, text]) => text.split('\n')
      .map((line, i) => ({ name, line: i + 1, text: line }))
      .filter(({ text }) => /['">]\?{2,}|\?{3,}|>\?</.test(text) || text.includes('�')))
    expect(lost).toEqual([])
  })
})
