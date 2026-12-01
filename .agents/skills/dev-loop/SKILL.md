---
name: dev-loop
description: Develop the integrated audio product toward usable capabilities and keep going until a stop condition. Use for any development work in this repository, and also when about to ask the owner a question, about to stop or end a turn, or about to delegate work to another model or agent. Not for questions or status-only reports.
---

# Development loop

## One unit of work

1. **Read**: `AGENTS.md`, the owner document it routes to, and the head of `$LSS_PRIVATE_ROOT/env-build/PROGRESS.md`. `git status --short` and `git worktree list` show unfinished work; existing edits have owners.
2. **Choose**: follow the scope of an explicit owner request. Otherwise select the first tier with open work: the development environment (gates, CI, review records, Skills, continuation, deployment, the owner's report path), the product foundation that lets one application do what the owner wants (existing tools are material: take over a part only where that is less work and sound, otherwise build it here), then individual features. Finish open work within that tier before choosing a new item from `docs/PRODUCT.md` by usable value, stress removed, frequency, difficulty, reach into other capabilities and safety. `scripts/whatsnext.py` shows deferred batches, unread tester reports and storage warnings. Add `--github` only when GitHub queries are authorized.
3. **Build**: one purpose per unit, in its own worktree and branch. Decide the delegate once (below).
4. **Measure**: deterministic checks first. Evidence goes to private storage. What cannot be measured is `Not checked` or `UNRESOLVED`, with the decision it would change.
5. **Review**: the engine that did not implement reviews the diff against the purpose. Fix and re-review once.
6. **Integrate**: merge into `main` after the check and review pass. Deploy a packaged build when it makes the owner's use better, with a rollback path.
7. **Record**: rewrite the PROGRESS head (current state, HEAD, checked/unchecked, next 1–3 items, owner-only decisions).

## Choose the usable result before the task

When environment work turns up a product weakness that the change did not introduce, record it as an issue and keep going. Fix it in the change only if the change introduced it.

Reuse accumulated successes as recipe components, not just as a list of tried technologies: decide what each prior output can supply, what remains missing, and which new role, input or order could fill it.

A function, test or trial is an execution unit, not the Product objective. Keep the same requested outcome across negative trials: change the technical route or establish the missing capability rather than closing at a small negative result or switching to an unrelated safe defect. A free file or a cheap independent bug is not by itself a reason to select work. State honestly when no usable improvement has yet been achieved.

## Before asking

Read the existing decisions first and settle what a command or record can settle. Ask only for what is genuinely the owner's: Product meaning reversals, the product name, an outward action the gates and permissions do not allow, a security setting. Hold only that part and continue everything else. Never ask "may I merge" or "is this OK"; do not send design links or check requests during development.

## Delegation

Decide once per unit, in this order, and record why an earlier option was unsuitable:

1. **Local AI** (Strata through `scripts/strata_task.py` in this checkout, see `../lss-local-draft/SKILL.md`) for a test or small function draft that a command can judge, within the ledger's open job kinds.
2. **Codex** for research, prototypes, implementation drafts and reviews that do not need this session's context.
3. **Claude** (this session) for Product decisions, design work in Claude's Design feature, review of every kept diff, integration and reports. Claude subagents are not used; if Codex and local AI are both unavailable, record why before using one.

The brief states purpose, inputs, write scope, output and stop condition. Reading jobs run with `-s read-only`. Codex cannot run this checkout's git; Claude runs tests, reviews and commits. PowerShell 7:

```powershell
$run = "$env:LSS_PRIVATE_ROOT/run/restart"; $job = 'job'
Get-Content -Raw -LiteralPath "$run/$job.txt" | codex exec -c 'model_reasoning_effort="high"' -C <worktree> --json -o "$run/$job.last.md" - > "$run/$job.events.jsonl"
```

Record the session ID (`thread.started`) and HEADs. Resume with `codex exec resume <id>`.

## Stop conditions

After each break point (a unit integrated, a unit closed as not adopted, or a draft saved with its stop reason) continue with the next unit unless:

1. no work can proceed autonomously and the rest waits on the owner;
2. the same failure repeats without new information (try an independent route instead);
3. a usage limit is reached on a route: Codex may be used up; Claude must not hit its limit, so before it, hand the next independent unit to Codex and collect it from the completion notice;
4. the owner says stop (a question gets an answer and a stop; an added remark is folded into the running work);
5. the context nears compaction: compact right after a break point, or save notes first when in the middle of a step.

The owner using the PC is not a stop. Launch heavy CPU work through `scripts/hidden_run.py` or `scripts/batch.py`. The shared policy in `scripts/dev_launch.py` starts it at BelowNormal and caps build and test parallelism at half the logical cores by default. Set `LSS_DEV_UNCAP_IDLE_CPU=1` to lift that cap on a known clear CPU reading. Launch GPU work through `scripts/gpu_run.py` and declare additional heavily used resources with `--needs`, or use a batch GPU step with `needs`. Sustained contention defers the matching start; batches keep the same step pending and retry when it clears. Brief spikes do not defer starts, running jobs continue, and work using other resources can proceed. When no safe work remains, record the concrete blocker and wait; never create work to spend usage.
