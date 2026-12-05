---
name: local-draft
description: 'Default first drafter for implementation and test code that a command can judge: hand it to the local Strata coder (one function, one test, or several steps through DeepSeek Harness) so the cloud model spends its tokens on design, review and product decisions. The ledger closes a job kind only when it measurably does not pay.'
---

# Local drafting through Strata

The allocation order between local AI, Codex and Claude is decided in the Delegation section of `../dev-loop/SKILL.md`; this skill covers the local-AI route.

Strata is the local coder model (`strata_dev.py`, engine/model under `<work root>\local-ai-*`; `python scripts/devenv_vars.py WORK_ROOT` prints `<work root>`). It pays only when the cloud model would otherwise have written the code itself **and** a command can judge the result. A draft the cloud must repair costs more than writing it, so the ledger below closes a kind that stops paying.

Paths are relative to the checkout root; use its `.venv/Scripts/python.exe`.

## Decide in this order

Delegation is the default for code and tests; the cloud model keeps design, product decisions, review of every kept diff and anything no command can judge.

The product capability is selected through `../dev-loop/SKILL.md` before drafting tasks. A small function or test is a delegation unit, not the product objective: keep the full chosen outcome, split its implementation as needed, and integrate the pieces through the actual product route. Judge availability and draft size do not select the development goal. Model setup remains proportionate to that goal and coordinated with its owner; local drafting does not become a separate setup objective.

1. **Can a command judge it?** An existing test, a test written first (itself a `test` job), or a script that exits 0 only when the result is right. With a judge, hand the first draft to Strata: one function or test (`code`/`test`, `strata_task.py`), or a change that needs a few read/edit/run steps or several functions or files in one workspace (`harness`, below). Without a judge, write the judge first, then delegate; an edit so small that the spec is as long as the code (a few lines) is written directly.
2. **Is the kind open?** `python scripts/strata_ledger.py gate code` (or `test`, `harness`). Exit 1 = the last window of that kind did not pay: write it yourself. Exit 0 = hand it over. A kind on probation (fewer than six records) is open and is used, not avoided: the ledger learns only from real jobs. `python scripts/strata_ledger.py report` shows the numbers.
3. **Size.** Prefer many small judged tasks to one large one: a function or test under about 60 lines per task, a harness job limited to what fits in its 32k context (about 6k prompt tokens of files read per step). Split larger work into judged pieces and delegate each piece; design stays with the cloud.

4. **Does the spec cost as much as the code?** The saving is the drafted output only. Code whose contract is the design you are still deciding (tests of semantics defined minutes ago, glue between several new pieces) needs a spec about as long as the code plus a review read, so it saves nothing: write it yourself. Code whose contract fits in a few sentences and whose body is several times longer (a parser, a fixture builder, tests of behaviour that already exists) is where Strata pays.

Start the job in the background and keep working on the next piece (design, the next judge, review of the previous diff). Delegating and then waiting idle costs more than writing it.

**A busy GPU is not a reason to change who drafts.** `strata_task.py` waits for the GPU lease by itself, so a product run, a GPU test or an installed-EXE scoring run only delays the draft. Decide by the questions above, then by timing: when other work can proceed meanwhile (the usual case: you are waiting on that same GPU job), queue the draft and continue; write it yourself only when the result blocks the next step, nothing else can proceed, and the GPU stays busy longer than writing it would take. Long GPU chains (several long product runs) are the time to queue judged drafts behind them, not to absorb those drafts into the cloud model. Work too large for Strata's context goes to the next option in that Delegation section.

## Run

Write `tasks.jsonl` (fields in the `scripts/strata_task.py` docstring: `id, file, function, spec, test, context_files`, or `test_file`/`test_function` for a test). Start it in the background and keep working on something else; the run waits for the GPU lease on its own, so it never fights a GPU test or product run, and `dev_quiet_mode` defers it (exit 3) when GPU work is not allowed:

    python scripts/hidden_run.py --log .cache/local-ai/<job>.log --protect <work root>/local-ai-runtimes/strata --protect <work root>/local-ai-models/strata/coder --protect <abs out dir> -- <abs python> scripts/strata_task.py <tasks.jsonl> --repo . --out <abs out dir>

(`--protect` widens the launcher's storage reservation so the lease inside `gpu_run` nests; without it the run fails with `nested expansion refused`. Use absolute paths. Copy `.state/strata-pin.json` and `.state/strata-development.json` into a fresh worktree's `.state` first. Measured 2026-11-04: model load plus a ~800-token function 148 s, a ~2500-token test 255 s; both passed on attempt 1, and the test draft needed a tidy-up of redundant imports.)

A passing draft stays in the working tree, unstaged. Read the diff before keeping it (the judge says it passes, not that it is the code you want); a failed draft restores the file byte for byte, so nobody edits a file while a task is drafting it (the restore erases those edits). Cut tasks so each task's judging command can pass with that task's draft alone: two functions judged by one test are one task, not two. Every run appends one row per task to `.state/strata-ledger.jsonl` of the main checkout (`strata_ledger.LEDGER`, shared by all worktrees).

### When the Coder does not fit in memory

The Coder needs about 16 GB of free RAM and commit at admission. When the machine has less (a product run, a browser and the desktop together), use the light model instead of writing the draft yourself: add `--local-model ornith-1.0-9b` to the same `strata_task.py` command with `--out` under `.cache/local-ai` (no `hidden_run`/`--protect` needed; `local_llm.py` serves it with llama-server behind the GPU lease). The registry records 5.5 GB each for Ornith's RAM working set and VRAM usage; starting it requires 9.6 GB of available RAM and the configured commit headroom. Its rows are counted as `<kind>@<model>` (`strata_ledger.py gate test@ornith-1.0-9b`), so it never opens or closes the Coder's kinds. Measured 2026-12-02 with the earlier light model Qwen 3.5 9B: two test tasks, 1 passed on the first attempt (load 6 s, 5 s draft); the other failed because the test file's own helpers were not in `context_files`. Always list the target test file in `context_files` when the test should reuse its helpers.

### Trials while the owner is away

Use `scripts/idle_local_ai.py` to try every kind of development job that has a machine check, including multi-file changes, review, and product evaluation. The on-demand ledger gate does not limit which idle trials can run. Review only patches whose checks passed. Use `--report` to find untried kinds and re-add representative jobs when the engine or model changes.

Allocation from the idle trials (rounds 1 to 4, all on 2026-12-04 JST, with judge diagnostics added in #151 and trial prompts or checks revised in #153, #155 and #156, plus the symptom-only fault trial of #157; `--report` has the counts):

| Job kind | First choice | When the Coder does not fit in memory |
|---|---|---|
| function drafts, test drafts, multi-file changes, finding a fault from symptoms | Strata Coder (function drafts 3/3 over all rounds; passed the round-4 test draft, multi-file change and fault trial) | Ornith 9B for short test drafts; do the other jobs yourself |
| review, summary, documentation draft | Strata general | Ornith 9B (passed review and summary in round 4, documentation 3/3 in earlier rounds); GPT-OSS 20B for review |
| product evaluation | Strata Coder (Strata general returned malformed JSON on the revised trial) | Ornith 9B or GPT-OSS 20B (both passed the revised trial) |
| operational tasks (read a README or docs page, latest version of a package or model, pinned installs into a given folder) | Strata through `scripts/local_agent.py` with explicit `--allow-read`, `--allow-cmd`, `--allow-web` or `--allow-write` | Do the task yourself if Strata is deferred or the result fails its check |

Qwen 3.5 9B is no longer the light fallback: in round 4 its test draft stopped at the output limit, its review and evaluation failed the schema check, and its fault-trial answer was malformed JSON. In the symptom-only fault trial, Ornith hit the output limit, while Qwen and GPT-OSS returned malformed JSON. Keep requested outputs short where the task permits.

## After a failure

Do the job yourself once. Do not re-spec and retry more than once. Three failures of a kind inside its window close it; `python scripts/strata_ledger.py reopen <kind> "<what changed: engine, model, prompt, task shape>"` starts a new window only with a recorded change.

## Setup state

`python scripts/strata_dev.py status` shows whether the server and model are installed. The coder model files live in `<work root>\local-ai-models\strata\coder` (about 58 GB, public download, SHA-256 pinned in `strata_dev.PROFILES`); `python scripts/strata_dev.py install --profile coder` restores them and may be run without asking. Measured limits: `release-evidence/strata-capability-20261031/RESULTS.md` (11 of 11 bounded functions, 8k context, about 120 s each).

## Harness: several steps in one small workspace (`harness` kind)

For a job that needs a few read/edit/run steps, not one function, DeepSeek Harness (`dsh`, local, own `DSH_HOME` under `<work root>\local-ai-runtimes\dsh`) drives Strata as the model:

1. Start Strata (`strata_dev.py --profile coder run` through `hidden_run.py`). The machine policy sets the context per model in `launch_profiles` of the main checkout's `.state/strata-development.json` (Coder 128k, int8 KV, MTP off; dsh needs at least 32k), which every worktree reads; `strata_dev.py --profile coder plan` shows `launch-iq1_m-128k`. `--profile general` runs the general Qwen3.8-Flash-Next IQ2_XS for development work that is not code (reading and summarising Evidence, papers and logs, Japanese reports, research jobs; measured 2026-11-05: an Evidence summary job PASS in 330 s, read its prose for a stray Chinese token and for design decisions it must not make). `--profile qwen36` runs Qwen3.6-35B-A3B (MTP GGUF) the same way, but at 128k its experts need about 19 GiB of host RAM and on this 31 GB machine it falls below the memory floor while loading (2026-11-05). The model loads in about a minute; `strata_dev.py stop` releases the GPU when done. `strata_task.py` takes the same `--profile`; `--no-ledger` keeps comparisons and replays out of the ledger.
2. `python scripts/dsh_local.py run --workspace <dir under C:/Users/<you>> --judge "<test command>" "<task>"`. The workspace has to be under the user profile (dsh's sandbox cannot get write access under `%LSS_C_WORK_ROOT%`). The judge decides PASS and the run is appended to the ledger as kind `harness` (`strata_ledger.py gate harness`).
3. Measured 2026-11-04 on tiny tasks (implement one function until a given test passes): 60 s and 62 s, PASS. Real multi-file work is unmeasured; the ledger window decides whether it pays. Do not run it beside GPU tests or image generation: Strata holds the GPU lease while it serves.

`setup` installs DeepSeek Harness (`0.2.1-rc.5`) and `dsh-free-search` (`0.9.32`) with npm `--force`. The plugin declares `^0.1.7-rc.1 || ^0.2.0-rc.1` for several Harness packages, and npm's prerelease matching excludes `0.2.1-rc.5` from that range; `--legacy-peer-deps` instead drops Harness packages and dsh no longer starts. `scripts/idle_local_ai_jobs.json` holds seven research questions, each as a `dsh` job and a `strata-mcp` job whose ID ends in `-mcp`; both use the same judge and record `run_started_at`, tool call counts and, for latest-version questions, `latest_at_start`. Research trials require an explicit `--add`. The `dsh` route loads the plugin from its installed file URL using a separate `DSH_HOME`. The runner selects the built-in `dsh-web-fetch-http` provider with `fetchProvider: http` and `fetchProviderTakeover: false`, which keeps its DNS and private-address checks and bypasses the plugin's browser renderer. Research tools send model-generated queries to external providers, and some judges query public APIs. `searchMaxQueries: 3` applies to each `web_search` call. The runner records tool call counts and final URLs from successful `web_fetch` calls. The system prompt tells the model to keep local file paths, user names, and machine details out of search queries and URLs. After the run, the runner scans search inputs and `web_fetch` URLs for known local paths and user names, fails trials with detected leaks, and redacts those values from stored research records. Requests may already have been sent by the time the check runs. Measured 2026-12-04 with Ornith 9B: an arXiv identifier question answered correctly in 18 s with the fetched arXiv page as its source.

The `strata-mcp` route starts a trial-owned Strata server on the `general` or `coder` profile and runs independently of DeepSeek Harness. Strata starts `scripts/mcp_guard_proxy.py` as the `free` stdio server using the trial worker’s Python interpreter. The proxy starts the pinned `dsh-free-search` 0.9.97 package with Node.js from `PATH`. Set `DEVENV_FREE_SEARCH_MCP` to override the package directory. Node receives only the allow-listed OS environment variables and the fixed settings `MCP_SEARCH_ENGINE=auto` and `MCP_BROWSER_FETCH=false`. Before generation, the runner checks Strata’s `/health`, verifies listener ownership, and uses `/mcp` to confirm that `free` is ready and both `free__web_search` and `free__web_fetch` are registered. The proxy checks the keys and values of all tool arguments for known local paths and user names before forwarding. It rejects matching calls and records the block locally so the runner can fail the trial even if the reply is interrupted. The runner also scans the returned tool trace and redacts the answer before creating the candidate patch or saving the research record. A URL enters `fetched_urls` when a successful, unskipped `free__web_fetch` result begins with the exact requested URL and an HTTP 2xx status. The judge matches each cited URL against those recorded strings before reading its host or path.

## Measured so far (2026-11-04, ledger `.state/strata-ledger.jsonl`)

`code` 1/1, `test` 6/6, `harness` 3/3 (2026-11-05 on Strata v0.2.10, Coder at 128k: the 10-task comparison passed 10/10 on the first attempt in 434 s with 13 GB RAM left free; dsh with the served 128k context and an 8192-token reply budget wrote 5 judged tests in 355 s). A draft always gets a read before it is kept. All kinds are open or on probation. Measurements: `release-evidence/local-coder-compare-20261105/README.md`.
