# State and local deployment

- `AN_STATE_DIR` selects application state. Keep the SQLite catalogue, derived files and WebView2 data on this machine. The application identifier is `local.audio-next`.
- `AN_WORKER_PYTHON` and `AN_MODELS_DIR` select the worker interpreter and model assets. Runtime and model artifacts stay in local storage.
- `LSS_DEV_STATE` contains development records. `LSS_PRIVATE_ROOT` contains private operational notes and publication policy inputs. Use separate temporary application state and fixtures for tests. Keep acceptance records in `AN_EVIDENCE_DIR`.
- Use `CARGO_TARGET_DIR` for external Cargo build output. Use Vite's outDir option for a frontend build intended for standalone verification.

## Prepare a local release

Build the exact integrated revision with the Tauri command from the desktop package. Prepare its worker runtime with `scripts/build_worker_runtime.ps1`. Record the executable and runtime hashes, required model identities, independent acceptance results and the rollback version. Run `tests/acceptance/run_acceptance.py` on the exact candidate with private evidence output and isolated product state. Use its help for the supported inputs.

The live release is switched only through the gated deployment, which checks that the candidate was built from an integrated revision and that its independent acceptance record matches the candidate. The gate in this revision refuses the new candidate layout, so the procedure ends at preparing and recording the candidate; `scripts/deploy_local.ps1` is not run on its own.
