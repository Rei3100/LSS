# audio-next

audio-next is the working name for a Windows desktop application that brings
library management, playback, editing, tagging, artwork, listening history,
music discovery, restoration, and the creation and comparison of listening
versions into one local workflow. The product aims to extract wanted sound,
including music from finished video, from the finished two-channel stereo mix
while preserving wanted singing and choir. The application reads its display
name from `product.json`.

The application is in development. Audio processing and the library stay on this
machine. External lookups and downloads require explicit permission. The app
keeps original files read-only and tracks where derived results come from.
See the [product capability map](docs/PRODUCT.md) for the status of each feature.

## Repository layout

- `.agents/` holds the shared development skills.
- `.claude/` holds Claude settings and skill entry points.
- `.codex/` holds Codex settings, hooks, and rules.
- `.githooks/` holds the repository's Git hook entry points.
- `.github/` holds GitHub workflows and CI configuration.
- `apps/` holds the Tauri and React desktop application.
- `crates/` holds the Rust core and related workspace crates.
- `docs/` holds product, development, and decision documentation.
- `gates/` holds the publication, review, and local deployment checks.
- `scripts/` holds CI and local development tooling.
- `tests/` holds repository, gate, and acceptance tests.
- `workers/` holds the Python separation worker and its dependencies.

## Build and test on Windows

Use Python 3.11, Node.js with npm, and Rust with Cargo. The Windows CI jobs
install FFmpeg with `choco install ffmpeg --version=9.1.0 -y --no-progress`.

From `apps/desktop`, build and test the desktop frontend.

```powershell
npm ci
npm run build
npm test
```

From the repository root, run the tester storage test, Rust tests, and Rust lints.

```powershell
python -m pip install pytest
python -B -m pytest -q -p no:cacheprovider tests/test_tester_storage.py
cargo test --workspace --locked --no-fail-fast
cargo clippy --workspace --all-targets --locked -- -D warnings
```

From `workers/separation`, install and test the worker.

```powershell
python -m pip install ".[test]"
python -m pytest -q
```

To run the full Windows CI jobs from the repository root, use
`python scripts/product_checks.py run --job worker` and then
`python scripts/product_checks.py run --job windows`. See the
[product checks configuration](.github/product-checks.json) and [CI guide](docs/dev/CI.md).

## Development rules

Start with [AGENTS.md](AGENTS.md). The [development guides](docs/dev/) explain
the local workflow and the [skills](.agents/skills/) give procedures for common tasks.

## Rights

All rights reserved. This repository grants no license to the project code or
assets. Third-party material remains subject to the terms listed in
[Third-party notices](THIRD_PARTY_NOTICES.md).
