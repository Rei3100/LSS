---
name: dev-loop
description: Develop this repository's product toward usable capabilities and keep going until a stop condition. Use for any development work in this repository, and also when about to ask the owner a question, about to stop or end a turn, or about to delegate work to another model or agent. Not for questions or status-only reports.
---

# Development loop

This procedure is shared by every product that uses this development environment. It holds no product meaning. The product's purpose, promises, capability order and verification commands are in the files that `AGENTS.md` routes to.

## One unit of work

1. **Read**: `AGENTS.md`, the owner document it routes to, and the head of the progress record named in `AGENTS.md` (under the private root; `python scripts/devenv_vars.py PRIVATE_ROOT` prints it from `DEVENV_PRIVATE_ROOT` or the former `LSS_PRIVATE_ROOT`). `git status --short` and `git worktree list` show unfinished work; existing edits have owners.
2. **Choose**: follow the scope of an explicit owner request. Otherwise select the first tier with open work: the development environment (gates, CI, review records, Skills, continuation, deployment, the owner's report path), then the product's own start order from the capability document that `AGENTS.md` routes to; when that document names none, the product foundation before individual features. Finish open work within that tier before choosing a new item from the product's capability document by usable value, stress removed, frequency, difficulty, reach into other capabilities and safety. `scripts/whatsnext.py` shows deferred batches, unread tester reports and storage warnings. Add `--github` only when GitHub queries are authorized. Choose again at every break point by reading this order and the owner document's principles; the progress record's **Next** list shows the order as it was when it was written, so before starting an item from it, check it against the latest owner decisions and this order.
3. **Build**: one purpose per unit, in its own worktree and branch. Decide the delegate once (below).
4. **Measure**: deterministic checks first, using the product's verification commands. Evidence goes to private storage. What cannot be measured is `Not checked` or `UNRESOLVED`, with the decision it would change.
5. **Review**: the engine that did not implement reviews the diff against the purpose. Fix and re-review once.
6. **Integrate**: merge into `main` after the check and review pass. Deploy a packaged build when it makes the owner's use better, with a rollback path. After the merge, run `python scripts/storage_sweep.py --retire-worktree <path> --github` from another checkout to move the worktree into the sibling `.retired` folder with its branch and contents; it keeps a worktree that has changes (including hidden ones), is not merged, is in use or contains another Git repository, and reports why.
7. **Record**: rewrite the progress record (below).

## Choose the usable result before the task

When environment work turns up a product weakness that the change did not introduce, record it as an issue and keep going. Fix it in the change only if the change introduced it.

Reuse accumulated successes as recipe components, not just as a list of tried technologies: decide what each prior output can supply, what remains missing, and which new role, input or order could fill it.

A function, test or trial is an execution unit, not the product objective. Keep the same requested outcome across negative trials: change the technical route or establish the missing capability rather than closing at a small negative result or switching to an unrelated safe defect. A free file or a cheap independent bug is not by itself a reason to select work. State honestly when no usable improvement has yet been achieved.

## Before asking

Read the existing decisions first and settle what a command or record can settle. Ask only for what is genuinely the owner's: product meaning reversals, the product name, an outward action the gates and permissions do not allow, a security setting. Hold only that part and continue everything else. Never ask "may I merge" or "is this OK"; do not send design links or check requests during development.

## Delegation

Decide once per unit, in this order, and record the decision before the job starts: append one line to `<private root>/run/delegations.jsonl` with `at`, `job`, `kind` (`code`, `test`, `harness`, `review`, `research`, ...) and `local` (the Strata attempt, or why local drafting was unsuitable). `scripts/whatsnext.py` reports a `code`, `test` or `harness` job with an empty `local` while that kind is open in the Strata ledger, together with the date of the last local draft, so a skipped step is visible at the next break point instead of when someone asks:

1. **Local AI** (Strata through `scripts/strata_task.py` in this checkout, see `../local-draft/SKILL.md`) for a test or small function draft that a command can judge, within the ledger's open job kinds.
2. **Codex** for research, prototypes, implementation drafts and reviews that do not need this session's context.
3. **Claude** (this session) for product decisions, design work in Claude's Design feature, review of every kept diff, integration and reports.

Usage is allocated within each five-hour window, not spent in a hurry. Codex may be used up at every reset; Claude ends each window close to its limit without reaching it. A Claude subagent is used only when Codex is exhausted and Claude would clearly be left over before its reset, with a lighter model and a bounded task, and never while Codex is working on the same unit. Record the reason when one is used.

The brief states purpose, inputs, write scope, output and stop condition, and quotes the owner document's principles that bear on the job rather than restating them from memory. Every job, reading jobs included, starts without `-s`, `--sandbox` or `-c sandbox_mode=...`, so Codex keeps the named `lss` permission profile and its deny-read entries; `-s read-only` would drop them. A reading job's brief forbids edits, and Claude checks `git status` in its worktree afterwards. Codex cannot run this checkout's git; Claude runs tests, reviews and commits. PowerShell 7:

```powershell
$root = python scripts/devenv_vars.py PRIVATE_ROOT
if ($LASTEXITCODE -ne 0 -or -not $root) { throw 'The private root is not available' }
$run = "$root/run/restart"; $job = 'job'
Get-Content -Raw -LiteralPath "$run/$job.txt" | codex exec -c 'model_reasoning_effort="high"' -C <worktree> --json -o "$run/$job.last.md" - > "$run/$job.events.jsonl"
```

Record the session ID (`thread.started`) and HEADs. Resume with `codex exec resume <id>`.

## Progress record

The progress record is a private file that always shows the present state only. Rewrite it in place at each break point; its history is the git history of the private folder. It has these parts:

- **Current state**: what the owner can use now (deployed build, its location), open branches and pull requests with their HEADs, what was checked and what was not.
- **Next**: the next one to three units in the order this procedure selects them, each with what ends it.
- **Waiting on the owner**: only decisions that are genuinely the owner's, each with the exact action and the condition it unblocks.
- **Stages**: one row per environment stage with its result, target, date and evidence.

Write it in ordinary complete sentences in the owner's language. Do not copy private handoff text into it; write the intent and where the source is.

## Stop conditions

After each break point (a unit integrated, a unit closed as not adopted, or a draft saved with its stop reason) continue with the next unit unless:

1. no work can proceed autonomously and the rest waits on the owner;
2. the same failure repeats without new information (try an independent route instead);
3. a usage limit is reached on a route: Codex may be used up; Claude must not hit its limit, so before it, hand the next independent unit to Codex and collect it from the completion notice. While Codex is used up, Claude implements the next independent unit itself and queues Codex's review for its reset; only the step that needs Codex's record waits;
4. the owner says stop (a question gets an answer and a stop; an added remark is folded into the running work);
5. the context nears compaction: compact right after a break point, or save notes first when in the middle of a step.

During a long run the project Stop hook (`scripts/hooks/allocation_guard.py`) checks the allocation at every stop. It acts while `long-run.json` in the development state names a future `until` (UTC ISO 8601; write it when the owner starts a long run, for example until the weekly reset). It blocks one stop when the Claude 5-hour window is more than 10 points behind the straight line to 99% at its reset (and the weekly window is not ahead), when the weekly reset is within 5 hours and at least 10 points of the weekly allowance are left (`DEVENV_CLAUDE_WEEKLY_RESET_HOURS`, `DEVENV_CLAUDE_WEEKLY_MIN_REMAINING_PERCENT`), or when nothing runs in the background. After the weekly reset Claude coordinates with minimal use, so a long run that spends the spare weekly allowance sets `until` to that reset. Then start the next independent unit in parallel with what is running, by the order above; waiting on one job is not a reason to end the turn. If the owner said to stop or only asked a question, or no useful work can proceed, stop again: the hook allows the second stop, and the stop conditions above always win over the hook. Within 2 points of 99% the hook never pushes, even when nothing runs. The usage numbers come from the statusLine (`claude-usage.json`); `scripts/whatsnext.py` shows them as `claude_usage` (UNKNOWN when the statusLine has not reported in 15 minutes).

The owner using the PC is not a stop. Launch heavy CPU work through `scripts/hidden_run.py` or `scripts/batch.py`. The shared policy in `scripts/dev_launch.py` starts it at BelowNormal and caps build and test parallelism at half the logical cores by default. Set `DEVENV_DEV_UNCAP_IDLE_CPU=1` (the former `LSS_` name is still read) to lift that cap on a known clear CPU reading. Launch GPU work through `scripts/gpu_run.py` and declare additional heavily used resources with `--needs`, or use a batch GPU step with `needs`. Sustained contention defers the matching start; batches keep the same step pending and retry when it clears. Brief spikes do not defer starts, running jobs continue, and work using other resources can proceed. When no safe work remains, record the concrete blocker and wait; never create work to spend usage.
