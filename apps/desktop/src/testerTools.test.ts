import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { expect, it } from 'vitest'
import { isReportShortcut, TesterTools } from './TesterTools'
import product from '../../../product.json'

it('opens a report on Ctrl+Shift+B without consuming composition or other shortcuts', () => {
  const shortcut = { code: 'KeyB', ctrlKey: true, shiftKey: true, altKey: false,
    metaKey: false, repeat: false, isComposing: false }
  expect(isReportShortcut(shortcut)).toBe(true)
  expect(isReportShortcut({ ...shortcut, code: 'KeyC' })).toBe(false)
  expect(isReportShortcut({ ...shortcut, ctrlKey: false })).toBe(false)
  expect(isReportShortcut({ ...shortcut, shiftKey: false })).toBe(false)
  for (const modifier of ['altKey', 'metaKey', 'repeat', 'isComposing'] as const) {
    expect(isReportShortcut({ ...shortcut, [modifier]: true })).toBe(false)
  }
})


it('renders the product name and the fallback revision before native build info arrives', () => {
  const markup = renderToStaticMarkup(createElement(TesterTools))
  expect(markup).toContain(`data-testid="build-version">${product.displayName} dev</summary>`)
  expect(markup).toContain('data-testid="open-report"')
})
