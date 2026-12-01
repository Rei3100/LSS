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
  const [image, setImage] = useState<string>()
  const [capturing, setCapturing] = useState(false)
  const [saving, setSaving] = useState(false)
  const dialog = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    void invoke<BuildInfo>('build_info').then(setBuild).catch(() => {})
    const shortcut = (event: KeyboardEvent) => {
      if (isReportShortcut(event) && !dialog.current?.open && !dialog.current?.dataset.capturing) {
        event.preventDefault()
        dialog.current?.showModal()
      }
    }
    const log = () => { void invoke('ui_error').catch(() => {}) }
    window.addEventListener('keydown', shortcut)
    window.addEventListener('error', log)
    window.addEventListener('unhandledrejection', log)
    return () => {
      window.removeEventListener('keydown', shortcut)
      window.removeEventListener('error', log)
      window.removeEventListener('unhandledrejection', log)
    }
  }, [])

  async function capture() {
    const form = dialog.current
    if (!form) return
    setCapturing(true)
    setStatus('')
    setImage(undefined)
    form.dataset.capturing = 'true'
    form.close()
    try {
      // Allow the report dialog to disappear before capturing the application window.
      await new Promise<void>(resolve => {
        const timeout = window.setTimeout(resolve, 250)
        requestAnimationFrame(() => requestAnimationFrame(() => {
          window.clearTimeout(timeout)
          resolve()
        }))
      })
      setImage(await invoke<string>('preview_report_image'))
    } catch {
      setStatus('画像を取得できませんでした。画像なしで保存できます。')
    } finally {
      form.showModal()
      delete form.dataset.capturing
      setCapturing(false)
    }
  }

  async function save() {
    setSaving(true)
    setStatus('')
    try {
      const path = await invoke<string>('save_report', { note, image: image ?? null })
      dialog.current?.close()
      setNote('')
      setImage(undefined)
      setStatus('保存しました。 ' + path)
    } catch (error) {
      setStatus('保存できませんでした。 ' + String(error))
    } finally {
      setSaving(false)
    }
  }

  return <>
    <details className="tester-tools">
      <summary data-testid="build-version">{build.displayName} {build.revision}</summary>
      <button type="button" data-testid="open-report" disabled={capturing || saving} onClick={() => { setStatus(''); dialog.current?.showModal() }}>
        不具合を記録
      </button>
      {build.diagnostic && <button type="button" onClick={() => {
        void invoke('open_devtools').catch(error => setStatus(String(error)))
      }}>開発者ツール</button>}
      {status && !capturing && !saving && !dialog.current?.open && <small role="status">{status}</small>}
    </details>
    <dialog ref={dialog} onCancel={event => { if (saving) event.preventDefault(); else setImage(undefined) }} className="report-dialog" aria-label="不具合を記録">
      <form onSubmit={event => { event.preventDefault(); if (!saving && !capturing) void save() }}>
        <label>不具合を記録
          <textarea data-testid="report-note" value={note} maxLength={2000} required disabled={saving}
            onChange={event => setNote(event.currentTarget.value)} />
        </label>
        <button type="button" data-testid="capture-report-image" disabled={saving || capturing}
          onClick={() => void capture()}>画像を確認する</button>
        {image && <>
          <img data-testid="report-image" src={`data:image/png;base64,${image}`} alt="保存する画像のプレビュー"
            style={{ maxWidth: '100%', maxHeight: '45vh', objectFit: 'contain' }} />
          <button type="button" disabled={saving} onClick={() => setImage(undefined)}>画像を外す</button>
        </>}
        {status && <small role="status">{status}</small>}
        <button type="button" disabled={saving} onClick={() => { setImage(undefined); dialog.current?.close() }}>閉じる</button>
        <button type="submit" data-testid="save-report" disabled={saving || !note.trim()}>保存</button>
      </form>
    </dialog>
  </>
}
