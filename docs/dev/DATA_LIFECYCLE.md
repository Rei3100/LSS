# State and local deployment

- `AN_STATE_DIR` selects application state. Keep the SQLite catalogue, derived files and WebView2 data on this machine. The application identifier is `local.audio-next`.
- `AN_WORKER_PYTHON` and `AN_MODELS_DIR` select the worker interpreter and model assets. Runtime and model artifacts stay in local storage.
- `LSS_DEV_STATE` contains development records. `LSS_PRIVATE_ROOT` contains private operational notes and publication policy inputs. Use separate temporary application state and fixtures for tests. Keep acceptance records in `AN_EVIDENCE_DIR`.
- Use `CARGO_TARGET_DIR` for external Cargo build output. Use Vite's outDir option for a frontend build intended for standalone verification.

## Prepare a local release

Build the exact integrated revision with the Tauri command from the desktop package. Prepare its worker runtime with `scripts/build_worker_runtime.ps1`. Record the executable and runtime hashes, required model identities, independent acceptance results and the rollback version. Run `tests/acceptance/run_acceptance.py` on the exact candidate with private evidence output and isolated product state. Use its help for the supported inputs.

The live release is switched only through the gated deployment, which checks that the candidate was built from an integrated revision and that its independent acceptance record matches the candidate. The gate in this revision refuses the new candidate layout, so the procedure ends at preparing and recording the candidate; `scripts/deploy_local.ps1` is not run on its own.

## Tester reports

Application logs and bug reports stay on this PC. Logs contain fixed event names, timestamps and numeric fields such as job IDs or OS error codes. Report exports filter older log entries to these same fields. When opening a GitHub Issue based on a report, developers must omit private paths and titles of works.

The application rotates four 256 KiB JSONL files under `logs` in the state directory. The version label opens the report menu, and Ctrl+Shift+B opens the same form. Before saving, review the note and optionally capture, preview or remove a window image. Each report includes the note, build and OS information, and up to 300 recent events. Reports go under `%LOCALAPPDATA%\audio-next\reports` or `AN_REPORTS_DIR` on a local Windows volume. The report directory and its parents must be ordinary directories. If the report is busy, the form keeps the note and image for a retry. Pass `--diagnostic` when launching the executable to enable detailed events and WebView2 developer tools. If startup fails and the state log cannot be written, a new time-stamped `startup-error-*.txt` file under `%LOCALAPPDATA%\audio-next` records the fixed event name `startup_error`; the four newest are kept. Run `python scripts/whatsnext.py` to see unread report folders and pass `--mark-report-read <folder>` after reading one. If the directory cannot be checked, the unread count is unknown.

## Schedule development storage cleanup

Run `python -B scripts/storage_sweep.py` first to review the candidates. The locations, free-space limits and age rules are under `development_sweep` in `scripts/storage_policy.json`. Run `python -B scripts/storage_sweep.py --run-pytest <pytest arguments>` to give pytest a dedicated temporary directory under the configured development root. A successful run records ownership of its output. The sweep can delete that output after 14 idle days. It holds the same lock as the pytest runner, pins the parent directories on Windows and rechecks ownership and contents, then renames the output to a unique name in the same parent directory. It verifies the renamed directory against the recorded identity before deleting it. If verification fails, it tries to restore the original name and reports the renamed path if restoration fails. Replacement of the target between rename and deletion by a malicious process running as the same Windows user is outside the scope of this development cleanup safeguard. Worktrees, Cargo incremental output and unmarked pytest folders are listed for inspection.

In Windows Task Scheduler, create a task with a daily trigger during an idle period. Set the action to your Python executable, arguments `-B "<checkout>\scripts\storage_sweep.py" --apply`, and **Start in** to the checkout directory. Run it under the account that owns the development directories.
