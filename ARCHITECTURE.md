# Architecture

Status: shell, playback and the separate inference worker adopted after spikes S1–S3 (section 7). Decisions are confirmed or replaced by measurements on the owner's machine (Ryzen 7 8745HX, 31 GB RAM, RTX 5060 Ti 16 GB, Windows 11).

## 1. Shape

```
React UI (WebView2)  --commands / events-->  Rust core  --JSON lines-->  inference workers (Python, GPU)
                                               |  playback engine (WASAPI)
                                               |  catalogue (SQLite, WAL)
                                               |  job runner, peak cache, file store
```

- **Desktop shell: Tauri 2 + React + TypeScript** *(pending spike S1)*. The UI is designed in Claude's Design feature and implemented as the product's own components; the design export is never interpreted at run time. The UI sends intents ("audition this region", "separate this edit") and receives the state it shows. PCM, whole library lists and raw waveforms never cross the IPC boundary; the core serves the visible window of rows and pre-computed min/max peaks.
  Fallbacks, in order: Electron with the same core as a sidecar (if WebView2/Tauri IME or drag-and-drop fails), a .NET WebView2 host.
- **Rust core** owns the catalogue, playback, jobs and files. It is the only writer of the database.
- **Inference workers** are separate processes (Python + PyTorch first, ONNX Runtime CUDA/TensorRT where a model converts with equal output). A worker crash never stops playback. Workers take the shared GPU lease and process one model run at a time, so jobs can pause or cancel between chunks.

## 2. Playback

- Output: one stream through `wasapi` (shared and exclusive, event-driven); the render thread only copies from pre-filled buffers and registers with MMCSS *(pending spike S2)*. Alternative: miniaudio through FFI.
- Decode: Symphonia; FFmpeg (LGPL build) for formats and video audio it does not cover.
- Gapless: decoder delay and padding handled per codec; next track pre-decoded; sample-exact joins tested with a split continuous signal.
- Rate changes: user chooses "keep stream continuous (resample)" or "reopen at the native rate"; the actual output rate is shown.
- DSP: built-in gain, ReplayGain/R128 and parametric EQ first; VST3/CLAP hosting later as a separate host process.

## 3. Catalogue and identity

- SQLite in WAL mode. Separate tables for work, song, recording, release, track, content (unique content hash and audio properties), location (file or archive member), region, derived item, provenance (inputs, ranges, model and runtime versions, parameters, output hash), preference and history.
- Each track references content, which can have multiple locations. Imported tag observations belong to content, and track corrections have separate storage. Artwork records identify embedded pictures or sidecars by location.
- Store analysis with the source asset, the interval it covers, the kind of observation and the analysis revision. Editing, search, repair and extraction can share these records within the recorded interval and asset. Keep direct observations, inferences and externally verified facts distinct.
- Long jobs never hold a write transaction. Outputs are written to a temporary path, hashed, moved into place, then registered in one short transaction; startup reconciles unregistered outputs.
- Search: original text, normalised text, reading and aliases. FTS5 trigram for three or more characters and a separate index path for one- and two-character Japanese queries.
- Fingerprints (Chromaprint and a local landmark index) only propose identities; they never merge or delete on their own.

## 4. Jobs

A job records its inputs, ranges, settings and output targets when it is queued, survives restart, shows real states (queued, running, stop requested, stopped, resumable, failed per item), and counts as complete only when its output is stored and registered. A failure of one item does not stop independent items; a shared cause (disk full) pauses the affected jobs together.

## 5. Models

Models are registered from an explicit download or a local file with repository, revision, file hash, licence, size and runtime. Registered models work offline. Weights are never stored in this repository.

## 6. Licences

Product code is intended for an MIT licence. GPL components (for example Rubber Band, Audacity code) are referenced for behaviour, not linked into the product; anything bundled is checked for its own terms before release.

## 7. Spikes and their decision rules

| Spike | Question | Adopt the proposal when |
|---|---|---|
| S1 shell | Can Tauri 2 + React show 12,000 tracks, search Japanese, accept dropped files, start fast? | release build works; queries under 50 ms; start to interactive under 1.5 s; IME and Explorer drop verified on the hidden desktop or by the owner's normal use |
| S2 playback | Can a Rust WASAPI stream run without underruns beside full CPU and GPU load, and are track joins sample-exact? | zero underruns in 30 s under each load with MMCSS; joins bit-exact for lossless formats |
| S3 worker | Can the old separation code run as a worker beside playback without glitches? | separation of a full song completes with zero observed underruns |

### Spike results (2026-12-01)

- **S1 adopted.** Tauri 2.13 + React 19 + Vite 7, release exe 10.3 MiB. Launch to the first rendered list of 12,000 tracks: 522–563 ms over three runs. Working set: exe 34 MiB; summed with six WebView2 children 380 MiB (shared pages counted more than once). Search over 12,000 tracks: 1–2 characters through LIKE 1.2 ms median, 3+ characters through FTS5 trigram 0.14 ms. Japanese IME, Explorer drag-and-drop and DPI scaling are not checked yet; the first packaged build checks them on the hidden desktop. WebView2 cannot start inside the Codex sandbox (GPU process access denied), so UI runs are done outside it.
- **S2 adopted for shared mode.** `wasapi` 0.28 + Symphonia 0.5.5. FLAC joins were bit-exact at both boundaries; MP3 encoder delay and padding were trimmed with zero shift. In a run with steady 10 ms callbacks, full CPU load with MMCSS "Pro Audio" showed no zero-padding events, while without MMCSS one run degraded badly; MMCSS is required. A GPU float16 matmul loop on the RTX 5060 Ti did not change callback timing compared with the idle run in the same session. That session's idle baseline itself showed about one 750 ms stall per second with silent buffers, unlike the first session; the cause is UNRESOLVED (likely the silent-buffer path or the endpoint idling) and is checked again with real PCM in the player.
- **S3 adopted.** The product playback engine (`crates/an-playback`, `examples/soak.rs`) played a digitally silent 44.1 kHz FLAC queue through the default endpoint (96 kHz shared mix) at zero volume while the separation worker extracted vocals from a 239 s 24-bit FLAC on the RTX 5060 Ti (BS-RoFormer route, 120 s including model load), with a release build compiling at the same time. Over 136 s: 13,568 callbacks, zero underruns, zero zero-padded callbacks, maximum callback lateness 3.54 ms. A 60 s idle run of the same engine showed the same lateness and no stalls, so the 750 ms idle stalls seen in the S2 spike belong to that spike's silent-buffer path, not to the endpoint.

## 8. Local deployment

`AN_DEPLOY_ROOT` contains application releases at `releases/<version>/audio-next.exe`,
versioned worker runtimes at `runtime/worker-<hash>/python.exe`, and shared models
under `models/`. Each worker runtime includes Python, the separation package,
its inference dependencies, and a manifest with check results and file hashes.
The app uses the configured worker and model paths when present. Otherwise it
locates the deployment root relative to the executable, reads `runtime/current.txt`
for the worker directory name, and uses `models/`. Application rollback changes
the selected application release and leaves the active worker runtime and models
in place. The extraction request and response carry the worker protocol version.

## 9. Not chosen

- Qt/QML: strong native option, but the Design output would have to be re-implemented in QML and the licence terms of the needed modules add cost.
- pywebview + Python core (old LSS): no standard signed-update path and a heavier process for a player that runs all day.
- Wails v3 (Go): viable, but splits the core between Go and the Rust audio code.
- libmpv as the playback engine: gapless behaviour across format changes is not sample-exact by design; kept as a candidate for video preview.

## Development and delivery

- The public guard checks publication candidates. CI classifies changes against the base policy, runs the required checks and reports one required `result`. Review receipts are bound to the reviewed revision and the B/C diff.
- The application catalogue, derived audio and WebView2 data live in product state. Development records use `DEVENV_DEV_STATE` (formerly `LSS_DEV_STATE`, still read). Test fixtures use temporary paths and subprocesses receive explicit isolated roots. See `docs/dev/DATA_LIFECYCLE.md`.
- Local deployment stores the executable, worker and models together under a bundle identity. The protected gate verifies the integrated source, the accepted bundle and the rollback target before atomically replacing the current pointer. Both launch shortcuts read that pointer, and running processes use their own bundle.
- The separation worker and development jobs use the same named Windows GPU mutex. Run a worker that acquires its own lease directly.
