# State and local deployment

- `AN_STATE_DIR` selects application state. Keep the SQLite catalogue, derived files and WebView2 data on this machine. The application identifier is `local.audio-next`.
- `AN_WORKER_PYTHON` and `AN_MODELS_DIR` select the worker interpreter and model assets for development and legacy installations. A bundled release uses its own runtime and models. Runtime and model artifacts stay in local storage.
- `DEVENV_DEV_STATE` contains development records. `DEVENV_PRIVATE_ROOT` contains private operational notes and publication policy inputs. During the move to the `DEVENV_` names the development scripts also read the former names (`LSS_DEV_STATE`, `LSS_PRIVATE_ROOT` and the other `LSS_` variables listed in `scripts/devenv_vars.py`). Scripts stop when the two names of a protected setting in that module specify different values. The publication gates read `DEVENV_PRIVATE_ROOT` to locate their private inputs. Use separate temporary application state and fixtures for tests. Keep acceptance records in `AN_EVIDENCE_DIR`.
- Use `CARGO_TARGET_DIR` for external Cargo build output. Use Vite's outDir option for a frontend build intended for standalone verification.

## Prepare a local release

1. Build from a clean checkout of the exact integrated commit with `npm run tauri -- build` from the desktop package. Set `CARGO_TARGET_DIR` outside the checkout. Build the worker with `scripts/build_worker_runtime.ps1` and follow the archive and dependency lock instructions in `workers/separation/README.md`. Supply the integrated commit as `-CandidateSha` and a temporary directory as `-OutputDirectory`. The worker manifest records that commit together with the verified dependency lock, Python distribution, FFmpeg and FFprobe executables, and MSST sources. Keep the build record with the full commit and the bundle identity produced below. Assemble the candidate in a private directory outside the checkout, the deployment root, and the worker build directory. Choose an empty or new directory with no links or junctions in its path. Assembly and freeze both require the source commit to be an ancestor of local `main`. The assembly script reads the release layout and model catalog from the commit, copies the executable, places the worker build at `runtime/<name>` where `<name>` is the `name` in the worker's `manifest.json`, and copies only the model assets the commit's catalog requires, including file-backed configs and auxiliary files, as independent regular files. It prints the worker name to use as `AN_RELEASE_WORKER`.

   ```powershell
   python -I -B scripts/assemble_candidate.py --commit $env:AN_RELEASE_COMMIT --exe <built-exe> --worker <worker-build-directory> --models <model-directory> --output $env:AN_RELEASE_CANDIDATE
   ```

2. Freeze the candidate and prepare a separate, empty temporary directory for acceptance. Set `AN_DEPLOY_ROOT` to the existing deployment directory. This example works for a first deployment. For an update, add `--rollback $env:AN_RELEASE_ROLLBACK` to the freeze command and set the variable to the full bundle identity from the deployment root's `current.txt`. The freeze stops if `--rollback` does not match the deployment root's `current.txt`.

   ```powershell
   python -I -B scripts/freeze_candidate.py --candidate $env:AN_RELEASE_CANDIDATE --commit $env:AN_RELEASE_COMMIT --worker $env:AN_RELEASE_WORKER --deploy-root $env:AN_DEPLOY_ROOT
   $acceptanceExe = python -I -B scripts/freeze_candidate.py --candidate $env:AN_RELEASE_CANDIDATE --prepare-acceptance $env:AN_ACCEPT_COPY
   ```

   Set `AN_EVIDENCE_DIR` to a directory outside the checkout and the acceptance copy. Set `AN_ACCEPT_REAL_INPUT` to an authorized local recording. Run this command from a standard (non-elevated) session:

   ```powershell
   python -B tests/acceptance/run_acceptance.py --exe $acceptanceExe --deployed-worker
   ```

   From an elevated shell for the same signed-in Windows account, use `tests/acceptance/run_limited.ps1`. WebView2 requires a standard token to create the app window on the hidden desktop. The helper passes absolute paths to a one-time interactive task at the Limited run level. It waits for the task to finish, removes it, and prints its log from the evidence directory. The account's PATH must include Git and FFmpeg. Use `-Python` to select a Python installation with the acceptance dependencies and `pythonw.exe` alongside `python.exe` if the default Python is a shim or lacks the dependencies.

   ```powershell
   .\tests\acceptance\run_limited.ps1 -Exe $acceptanceExe -EvidenceDir $env:AN_EVIDENCE_DIR -RealInput $env:AN_ACCEPT_REAL_INPUT
   ```

   Acceptance hashes the bundle before and after the run and checks the running app's source revision. All required stages must pass, including startup, playback and real extraction. Native Explorer drop may be unverified because the isolated browser automation cannot generate it. Copy `result.json` to the candidate as `acceptance.json` and record its digest:

   ```powershell
   python -I -B scripts/freeze_candidate.py --candidate $env:AN_RELEASE_CANDIDATE --record-acceptance --discard-acceptance-copy $env:AN_ACCEPT_COPY
   ```

   The command discards the copy after recording the passing receipt. If acceptance fails, keep `result.json` and the logs in `AN_EVIDENCE_DIR` and run the same command with only `--discard-acceptance-copy $env:AN_ACCEPT_COPY` as the action. The discard action requires a matching ownership marker and refuses a copy that fails any validation check.

   If a stage fails once, use `--prepare-acceptance` to copy the same frozen candidate to a new empty directory and rerun the entire acceptance suite from the beginning. Record only the `result.json` from one complete run in which all required stages passed. Do not edit `result.json` or combine stages from different runs. The gate accepts a single acceptance receipt hash for the approved bundle. If two consecutive runs fail, stop deployment of that candidate and document the failures in an issue. Keep the evidence directories from the failed runs and list them in the build record and release Evidence alongside the directory for the recorded run, if there is one. Apply the same retry, stop and evidence rules to acceptance after step 5. For that retry, run the full suite again against the same deployed bundle and keep its evidence separately from the receipt already recorded for deployment.

3. Independently verify the clean integrated build and the acceptance evidence for the same bundle identity. An administrator verifies the main commit through a trusted channel and installs the gate from that commit with PowerShell 7. Supply `-TrustedMain`, `-Repository`, `-DeployRoot`, an administrator-controlled Python 3.11+ via `-Python`, and `-ApprovalFile`. The approval file maps each authorized bundle identity to an object containing the full `source_commit`, the `acceptance_sha256`, and `independent_review: true`. Add an entry only after verifying the build record, receipt and independent review together. Keep the selected and rollback approvals when rotating the installation. Install to a fresh directory under an administrator-controlled parent. To replace an existing installation, have the administrator publish the completed copy at the configured location while the gate is idle. Use a current trusted main commit when authorizing newer builds.

   Before reinstalling the gate, run `gates/install_gates.ps1` with `-WhatIf` and check that neither Git nor GitHub CLI has a `refused` entry in the plan's `tools`. Run the check with the same tool paths or PATH that the administrator will use for the installation. If `gh.exe` is only available under a user's directory, such as a Scoop shim, an administrator runs `winget install --id GitHub.cli --scope machine` to install it under `C:\Program Files\GitHub CLI` and passes `-Gh 'C:\Program Files\GitHub CLI\gh.exe'` to the installer. Use `-Git` to specify the Git executable when needed.

4. The installed gate is in `C:\ProgramData\DevEnv\gates` (administrator-owned, see `gates/ENTRY_POINTS.md`). Use `DEVENV_DEPLOY_GATE_HOME` to select a test installation. Check and apply from the candidate's repository. The same protected gate authorizes both deployment and rollback. The deploy root is fixed by the administrator's installation.

   ```powershell
   pwsh -NoProfile -File scripts/deploy_local.ps1 -Candidate $env:AN_RELEASE_CANDIDATE -CheckOnly
   pwsh -NoProfile -File scripts/deploy_local.ps1 -Candidate $env:AN_RELEASE_CANDIDATE
   pwsh -NoProfile -File scripts/deploy_local.ps1 -Rollback $env:AN_RELEASE_ROLLBACK
   ```

   The gate verifies the complete candidate and the installed files before replacing `current.txt`. Each installed release links to shared model files at `models/<sha256>` in the deployment root. Use a filesystem that supports hard links, such as NTFS. When a link cannot be created, deployment stops before selecting the candidate. Run the rollback command only after an update with a retained rollback bundle.

   After switching versions, deployment and rollback keep the selected release and the previously selected release, then remove older bundle directories, unreferenced shared models and incomplete staging directories under the deployment lock. Close applications from older releases before switching if they still need their bundled files. If cleanup encounters a locked file or an unsafe path, the gate reports a retention warning and the selection remains in effect.

   If the current release fails verification, add `-Recover` to the candidate check and apply commands (`--recover` when calling the installed gate directly). The candidate still needs full verification and protected approval. Recovery records the operation in `bundle.json` and keeps the release that was selected before it. If `current.txt` cannot be read, recovery stops so it can be retried; if it names no existing release, recovery removes no old release. For an EXE-only installation, use a fresh deployment root and the first-deployment commands. Immediately after that migration, rollback to the old EXE-only version is unavailable.

5. Once per installation, point the normal and diagnostic Start menu shortcuts at the installed gate. For launch without a console window, target `pythonw.exe` from the same protected Python installation with arguments `-I -B "<installed-gate-directory>\deploy_gated.py" --installed --launch`. Append `--diagnostic` in the diagnostic shortcut. Both shortcuts then resolve the same pointer at every launch. Retarget any old shortcut that points directly at an EXE. Record the selected identity and rollback identity in release Evidence.

The gate's code and approvals depend on the administrator-controlled directory, its parent directories and the pinned interpreter, including its libraries. Build provenance and independent review are administrator attestations. The gate checks approved identities and receipt hashes. The gate prevents deployment mistakes, and protection against writes by another process running as the same Windows user depends on an administrator restricting write access to the deployment root with Windows ACLs. Deployment and rollback verify all file hashes. Launch verifies the deployment record, the EXE, the worker interpreter and manifest, and worker files up to 1 MiB by hash, and checks the presence and sizes of the other worker files and models. Keep the deployment directory outside development cleanup roots.

## Prepare a public release

For a release the owner has approved for public distribution, make it easy for someone new to the project to find a compatible package from the project page, follow the setup instructions and provide feedback. State which features the package supports and the terms under which it is distributed. The owner decides what to publish and when.

## Tester reports

Application logs and bug reports stay on this PC. Logs contain fixed event names, timestamps and numeric fields such as job IDs or OS error codes. Report exports filter older log entries to these same fields. When opening a GitHub Issue based on a report, developers must omit private paths and titles of works.

The application rotates four 256 KiB JSONL files under `logs` in the state directory. The version label opens the report menu, and Ctrl+Shift+B opens the same form. Before saving, review the note and optionally capture, preview or remove a window image. Each report includes the note, build and OS information, and up to 300 recent events. Reports go under `%LOCALAPPDATA%\audio-next\reports` or `AN_REPORTS_DIR` on a local Windows volume. The report directory and its parents must be ordinary directories. If the report is busy, the form keeps the note and image for a retry. Pass `--diagnostic` when launching the executable to enable detailed events and WebView2 developer tools. If startup fails and the state log cannot be written, a new time-stamped `startup-error-*.txt` file under `%LOCALAPPDATA%\audio-next` records the fixed event name `startup_error`; the four newest are kept. Run `python scripts/whatsnext.py` to see unread report folders and pass `--mark-report-read <folder>` after reading one. If the directory cannot be checked, the unread count is unknown.

## Claude allocation state

The development state directory holds three small files for the allocation hook (`scripts/hooks/allocation_guard.py`). `claude-usage.json` is rewritten by the statusLine command with the latest 5-hour and weekly rate limits; it is regenerable and holds no account data beyond percentages and reset times. `claude-stop-event.json` keeps only the field names of the last Stop hook input and the number of background tasks, to check what the harness sends. `long-run.json` (`{"until": "<UTC ISO 8601>", "reason": "..."}`) is written by the agent when the owner starts a long run; after `until` it has no effect and may be deleted.

## Schedule development storage cleanup

From another checkout of the same repository, run `python -B scripts/storage_sweep.py --retire-worktree <path>` to move a linked, unlocked worktree to a sibling `.retired` directory with `git worktree move`. The worktree must have a clean, merged branch, only regenerable ignored content, no nested Git repository, no links or reparse points, and no running process using it. Git index entries marked assume-unchanged or skip-worktree also prevent archiving because they can hide local edits from Git status. Use `--github` to check the exact HEAD of a squash-merged pull request and `--check` to preview the move.

The command preserves the branch and all worktree contents. After a move it checks that Git's registration and the archive's `.git` file point to each other. If they disagree, it tries `git worktree repair` and checks again. If the links are still inconsistent, it reports an error with the original path, archive path, and remaining issues. The archive stays in place for a future, separate deletion procedure that is not yet available.

Run `python -B scripts/storage_sweep.py` first to review the candidates. The locations, free-space limits and age rules are under `development_sweep` in `scripts/storage_policy.json`. Run `python -B scripts/storage_sweep.py --run-pytest <pytest arguments>` to give pytest a dedicated temporary directory under the configured development root. A successful run records ownership of its output. The sweep can delete that output after 14 idle days. It holds the same lock as the pytest runner, pins the parent directories on Windows and rechecks ownership and contents, then renames the output to a unique name in the same parent directory. It verifies the renamed directory against the recorded identity before deleting it. If verification fails, it tries to restore the original name and reports the renamed path if restoration fails. Replacement of the target between rename and deletion by a malicious process running as the same Windows user is outside the scope of this development cleanup safeguard. Worktrees, Cargo incremental output and unmarked pytest folders are listed for inspection.

In Windows Task Scheduler, create a task with a daily trigger during an idle period. Set the action to your Python executable, arguments `-B "<checkout>\scripts\storage_sweep.py" --apply`, and **Start in** to the checkout directory. Run it under the account that owns the development directories. List the task in `watched-tasks.json` of the development state (`{"tasks": [{"name": "<task path>", "max_age_hours": 26}]}`, where the task path is the full Task Scheduler path: a backslash, any folders, and the task name); `scripts/whatsnext.py` then reports each listed task's state, last result and age, and marks a missing, failed or overdue task, so a stopped cleanup or scan is seen at the next break point.
