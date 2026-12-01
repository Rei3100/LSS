---
name: lss-release
description: Prepare or resume an LSS release from exact package identities and existing acceptance receipts. Use for candidate build, freeze, independent verification, deployment or rollback requests, not ordinary development changes.
---

# LSS release continuation

Paths are relative to the checkout root. Read "Prepare a local release" in `docs/dev/DATA_LIFECYCLE.md` for the maintained commands and `docs/dev/AGENT_PLAYBOOK.md` for lane ownership. This skill chooses where to resume; the runbook owns the release procedure.

## Establish the existing stage

Locate the task's existing handoff, candidate hashes, verdict and acceptance receipts. Use the private progress page and the deployment root's `current.txt` files to locate the installed application and worker runtime, then verify its actual artifact identity when the decision depends on deployment. A branch name, a PASS marker or the newest directory alone does not establish a stage.

| Evidence for the requested artifact | Next action |
|---|---|
| No package for the intended integrated commit | Build that exact commit with the Tauri build and `scripts/build_worker_runtime.ps1`, hidden, following the runbook |
| Built package, no valid freeze | Run `scripts/freeze_candidate.py` to record the EXE, worker, required model files and retained rollback version |
| Frozen bytes and manifest, missing packaged receipts | Run packaged acceptance on isolated copies of the frozen files, then attach its EXE-bound receipt with `--record-acceptance` |
| Builder checks complete, no independent verdict for these bytes | Hand off the frozen identity and changed surfaces to a distinct verifier |
| Independent PASS for these bytes and supported scope | Run the installed `deploy-gated.cmd --check-only`, then use the same gate for authorized deployment |
| Candidate already installed with identity established | Complete only missing installed-path acceptance and release records |
| FAIL, HOLD or contradictory identities | Resolve the concrete blocker; preserve the prior known-good release |

Reuse a receipt only when artifact identity, relevant inputs/state, check scope and result match the current claim. Changed bytes require a new candidate; an old verdict does not certify it. Do not run workers from the frozen tree or modify it to make a check pass. Use the runbook's single installed-release comparison for stale A/B baselines, not a replay of intermediate candidates.

## Finish the requested stage

The request and existing conversation determine permission to deploy, rollback, finalize or remove anything. A skill invocation or an independent PASS grants no new permission. Carry authorized preparation through to a concrete candidate before requesting any missing deployment authorization; do not ask again for authorization already given.

Run installed checks through the existing hidden/isolated Product-path harnesses. Preserve mutable user state and known-good rollback. Record the source commit, EXE/package hashes, verifier verdict, installed receipt, supported/unknown scope and rollback pointer in the existing release Evidence and release record; update the affected current/validation facts in the same commit. For authorized rollback, use the runbook command with the recorded retained version. Stop when the requested stage is achieved or its concrete blocker is recorded, not at a newly invented certification stage.
