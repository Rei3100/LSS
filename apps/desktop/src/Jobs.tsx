import { useEffect, useState } from 'react'
import { duration } from './format'
import { extraction, poll, type Job, type JobEvent, type JobState } from './extractionApi'
import './extraction.css'

const labels: Record<JobState, string> = {
  queued: '待機', running: '実行中', stop_requested: '停止を要求中', stopped: '停止済み',
  resumable: '再開できる', failed: '失敗', completed: '完了',
}
const groups: { label: string, id: string, states: JobState[] }[] = [
  { label: '実行中', id: 'running', states: ['running', 'stop_requested'] },
  { label: '待機と要確認', id: 'waiting', states: ['queued', 'resumable', 'stopped'] },
  { label: '完了と失敗', id: 'finished', states: ['completed', 'failed'] },
]
const phases: Record<string, string> = {
  preparing_input: '入力の準備', validating_input_signal: '入力音声の確認', checking_runtime: '実行環境の確認',
  hashing_input: '入力のハッシュ確認', waiting_for_gpu: 'GPU の空き待ち', separating: '分離', verifying: '結果の確認',
  writing_outputs: '出力の書き込み', publishing: '出力の保存', registering: 'カタログに登録中', registered: '登録完了',
}
const date = (seconds: number) => new Date(seconds * 1000).toLocaleString('ja-JP')
function phase(event: JobEvent) {
  const name = event.details?.waiting_for_gpu ? 'waiting_for_gpu' : event.phase
  return phases[name] ?? name
}

function progress(event?: JobEvent) {
  const details = event?.details
  const completed = details?.completed_blocks ?? details?.completed_bytes
  const total = details?.total_blocks ?? details?.total_bytes
  return completed !== undefined && total && total > 0 ? Math.min(completed / total, 1) : undefined
}

export function JobsScreen({ initialId }: { initialId: number | null }) {
  const [queue, setQueue] = useState<Awaited<ReturnType<typeof extraction.queue>> | null>(null)
  const [selected, setSelected] = useState(initialId)
  const [readError, setReadError] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => poll(extraction.queue, value => {
    setQueue(value)
    setReadError(null)
  }, setReadError), [])

  const jobs = queue?.jobs ?? []
  const job = jobs.find(item => item.id === selected) ?? jobs[0]
  const count = (states: JobState[]) => jobs.filter(item => states.includes(item.state)).length

  async function act(action: () => Promise<void>) {
    setBusy(true)
    setActionError(null)
    try {
      await action()
      setQueue(await extraction.queue())
    } catch (reason) {
      setActionError(String(reason))
    } finally {
      setBusy(false)
    }
  }

  return <section className="jobs-screen" data-testid="jobs-screen">
    <header className="topbar">
      <h1>処理</h1>
      <span className="secondary">実行中 {count(groups[0].states)} · 待機 {count(['queued'])} · 要確認 {count(['resumable'])}</span>
      <div className="spacer" />
      <button data-testid="jobs-pause" disabled={busy || !queue} aria-pressed={queue?.paused ?? false}
        onClick={() => void act(() => extraction.pause(!queue?.paused))}>
        {queue?.paused ? '待機中の処理を開始' : '次の処理を一時停止'}
      </button>
    </header>
    {(readError || actionError) && <div role="alert" className="notice error">{readError ?? actionError}</div>}
    <div className="jobs-body">
      <main className="jobs-list" aria-label="処理の一覧">
        {!queue && !readError && <div className="empty" role="status">処理を読み込み中…</div>}
        {queue && jobs.length === 0 && <div className="empty">投入された処理はありません。</div>}
        {groups.map(group => {
          const rows = jobs.filter(item => group.states.includes(item.state))
          return <section key={group.id} data-testid={'jobs-group-' + group.id}>
            <h2 className="section-label">{group.label}</h2>
            {rows.map(row => <button className={'job-row' + (job?.id === row.id ? ' selected' : '')}
              key={row.id} data-testid={'job-row-' + row.id} data-job-state={row.state}
              aria-pressed={job?.id === row.id} onClick={() => setSelected(row.id)}>
              <span className="job-row-main">
                <strong>{row.request}</strong> <span className="muted">{row.title} · 全体</span>
                <span className="job-row-progress">
                  {(row.state === 'running' || row.state === 'stop_requested' || row.state === 'completed') &&
                    <progress aria-label="処理の進捗" value={row.state === 'completed' ? 1 : progress(row.events.at(-1))} max={1} />}
                </span>
                <small>{row.reason ?? (row.events.length ? phase(row.events[row.events.length - 1]) : '')}</small>
              </span>
              <span className="extraction-state">{labels[row.state]}</span>
            </button>)}
          </section>
        })}
      </main>
      <aside className="jobs-inspector panel" aria-label="処理の詳細" data-testid="job-details">
        {job ? <JobDetails job={job} busy={busy} act={act} /> : <span className="muted">処理を選ぶと詳細を表示します。</span>}
      </aside>
    </div>
  </section>
}

function JobDetails({ job, busy, act }: { job: Job, busy: boolean, act: (action: () => Promise<void>) => Promise<void> }) {
  const providers = [...new Set(job.events.flatMap(event => event.details?.provider ? [event.details.provider] : []))]
  const models = Object.keys(job.method?.engines_used?.models ?? {})
  const method = [...new Set([...providers, ...models])].join('、')
  const elapsed = job.startedAt === null ? null : ((job.finishedAt ?? Math.floor(Date.now() / 1000)) - job.startedAt) * 1000
  return <>
    <h2>{job.request}</h2>
    <span className="secondary">{job.title} · {labels[job.state]}</span>
    <dl className="metadata">
      <dt>入力</dt><dd>{job.input}{job.archiveEntry && <div>{job.archiveEntry}</div>}</dd>
      <dt>範囲</dt><dd>全体</dd>
      <dt>方式</dt><dd>{method || '自動選択'}{job.method?.recipe_id && <details><summary>レシピ ID</summary>{job.method.recipe_id}</details>}</dd>
      <dt>出力先</dt><dd>{job.outputDir}</dd>
      <dt>投入</dt><dd>{date(job.createdAt)}</dd>
      {elapsed !== null && <><dt>処理時間</dt><dd>{duration(Math.max(0, elapsed))}</dd></>}
      {job.reason && <><dt>理由</dt><dd className={job.state === 'failed' ? 'error' : 'warning'} data-testid="job-reason">{job.reason}</dd></>}
    </dl>
    <h3 className="section-label">工程</h3>
    <ol className="job-events" data-testid="job-events">
      {job.events.map((event, index) => <li key={index}>
        <i className="dot" aria-hidden="true" />
        <span>{phase(event)}{event.details?.provider && <small> {event.details.provider}</small>}</span>
        <time>{date(event.at)}</time>
      </li>)}
    </ol>
    <div className="extraction-actions">
      {['queued', 'running', 'resumable'].includes(job.state) &&
        <button disabled={busy} data-testid="job-cancel" onClick={() => void act(() => extraction.cancel(job.id))}>
          {job.state === 'running' ? '停止を要求' : '取り消す'}
        </button>}
      {['stopped', 'resumable', 'failed'].includes(job.state) &&
        <button className="primary" disabled={busy} data-testid="job-retry" onClick={() => void act(() => extraction.retry(job.id))}>最初から実行</button>}
    </div>
  </>
}
