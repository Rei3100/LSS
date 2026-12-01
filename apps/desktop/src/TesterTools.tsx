import { invoke } from '@tauri-apps/api/core'
import { useEffect, useRef, useState } from 'react'
import product from '../../../product.json'

interface BuildInfo {
  displayName: string
  revision: string
  diagnostic: boolean
}

export function isReportShortcut(event: Pick<KeyboardEvent, 'code' | 'ctrlKey' | 'shiftKey' | 'altKey' | 'metaKey' | 'repeat' | 'isComposing'>) {
  return event.code === 'KeyB' && event.ctrlKey && event.shiftKey && !event.altKey &&
    !event.metaKey && !event.repeat && !event.isComposing
}

export function TesterTools() {
  const [build, setBuild] = useState<BuildInfo>({ displayName: product.displayName, revision: 'dev', diagnostic: false })
  const [note, setNote] = useState('')
  const [status, setStatus] = useState('')
  const [saving, setSaving] = useState(false)
  const dialog = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    void invoke<BuildInfo>('build_info').then(setBuild).catch(() => {})
    const shortcut = (event: KeyboardEvent) => {
      if (isReportShortcut(event)) {
        event.preventDefault()
        dialog.current?.showModal()
      }
    }
    const log = (message: string) => { void invoke('ui_error', { message }).catch(() => {}) }
    const error = (event: ErrorEvent) => log(event.message)
    const rejection = (event: PromiseRejectionEvent) => log(String(event.reason))
    window.addEventListener('keydown', shortcut)
    window.addEventListener('error', error)
    window.addEventListener('unhandledrejection', rejection)
    return () => {
      window.removeEventListener('keydown', shortcut)
      window.removeEventListener('error', error)
      window.removeEventListener('unhandledrejection', rejection)
    }
  }, [])

  async function save() {
    setSaving(true)
    setStatus('')
    dialog.current?.close()
    try {
      // Let the window paint the underlying screen before requesting native capture.
      await new Promise<void>(resolve => {
        const timeout = window.setTimeout(resolve, 250)
        requestAnimationFrame(() => requestAnimationFrame(() => {
          window.clearTimeout(timeout)
          resolve()
        }))
      })
      const path = await invoke<string>('save_report', { note })
      setNote('')
      setStatus('保存しました ' + path)
    } catch (error) {
      setStatus('保存できませんでした。' + String(error))
      dialog.current?.showModal()
    } finally {
      setSaving(false)
    }
  }

  return <>
    <details className="tester-tools">
      <summary data-testid="build-version">{build.displayName} {build.revision}</summary>
      <button type="button" data-testid="open-report" onClick={() => { setStatus(''); dialog.current?.showModal() }}>
        不具合を記録
      </button>
      {build.diagnostic && <button type="button" onClick={() => {
        void invoke('open_devtools').catch(error => setStatus(String(error)))
      }}>開発者ツール</button>}
      {status && <small role="status">{status}</small>}
    </details>
    <dialog ref={dialog} className="report-dialog" aria-label="不具合を記録">
      <form onSubmit={event => { event.preventDefault(); if (!saving) void save() }}>
        <label>不具合を記録
          <textarea data-testid="report-note" value={note} maxLength={2000} required
            onChange={event => setNote(event.currentTarget.value)} />
        </label>
        {status && <small role="status">{status}</small>}
        <button type="button" onClick={() => dialog.current?.close()}>閉じる</button>
        <button type="submit" data-testid="save-report" disabled={saving || !note.trim()}>保存</button>
      </form>
    </dialog>
  </>
}
