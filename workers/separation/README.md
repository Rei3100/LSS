# audio-next separation worker

`an_separation` is a local Python 3.11 worker for wanted-sound extraction. It runs one job at a time and leaves file registration to the audio-next core. It reads supported non-Ogg files in place through libsndfile. It uses `ffprobe` on PATH to inspect Ogg files and inputs that libsndfile cannot open. When selecting among probed streams, the worker excludes streams flagged or named as alternate mixes. Video and inputs with multiple audio streams require stereo. For audio-only input with one audio stream, mono is also eligible. When exactly one stream qualifies, the worker uses it. With several candidates, it selects a stream only if exactly one has a title or handler name that identifies it as the finished mix. The worker ignores the default playback flag during selection. It holds the request if no stream qualifies or the choice remains ambiguous. A libsndfile-readable Ogg with one stream can be read in place after selection. When decoding is needed, `ffmpeg` on PATH decodes the selected stream to float WAV at the original rate and channel count.

## Create the environment on Windows

Run from `workers/separation` with Python 3.11 available to uv.

```powershell
uv venv --python 3.11 .venv
$workerPython = ".venv\Scripts\python.exe"
uv pip install --python $workerPython torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $workerPython -e ".[inference,test]"
& $workerPython -m an_separation --models-dir <absolute-model-directory>
```

The inference worker uses CUDA device 0 and shares the Windows `Local\LSS-CUDA-Device-0-v1` mutex with old LSS. The job thread acquires and releases the mutex. The worker reports contention and checks cancellation while it waits. Tests inject a no-op lease, a fake CUDA probe and fake separators. For tests alone, install `.[test]` and run `& $workerPython -m pytest`. Torch is unnecessary for those tests.

For the MSST routes, provision the six model definition files from upstream commit `2ba884c2083070c4061fb2d5e3afc41e32420b8a` before installing a non-editable package. With a local archive of that commit, run `& $workerPython scripts/fetch_vendor.py --archive <source-zip>`. Invoking the script without `--archive` fetches the pinned **source code** archive. The script checks each selected Git blob before writing the files under `vendor/msst/models/`. It can be rerun against an existing installation with matching files. The source setup does not acquire model weights.

## Register the model files

[models.toml](an_separation/models.toml) records each model ID, its source URL, revision, byte size, SHA-256, licence and configuration. Place the assets you need at their registered `path` entries under `--models-dir`, preserving the relative directory names. MSST entries have an external YAML configuration with its own size and hash. The other entries identify the configuration built into their adapter and list additional files such as tokenizers under `assets`. The pinned Deux files carry individual SHA-256 revisions because the old ledger recorded URLs on `main`.

The worker verifies the assets used by each job before loading their contents and resolves paths within the model directory. It never downloads a missing asset. PANNs CNN14 is used for source classification and verification. The selected route determines the other required models. Out-of-lexicon Japanese may additionally need Marian, LaBSE or multilingual MiniLM. A missing interpretation asset leaves affected requests held while known requests can continue.

The vendor licences are included under `vendor/msst`, `vendor/sfc_locoformer` and `vendor/sam_audio`, including the separate DACVAE terms. Model terms are recorded per entry in the manifest. The AudioSet relation data includes its CC BY-SA 4.0 attribution in the source file.

## JSON-lines protocol v1

Send UTF-8 JSON objects, one per line. Every request has `v: 1`, an `op` and a nonblank string `id`. Use a distinct ID for each request, and use the extraction's ID when cancelling it. Normal logs and provider diagnostics go to stderr.

```jsonl
{"v":1,"op":"ping","id":"probe"}
{"v":1,"op":"version","id":"version"}
{"v":1,"op":"probe","id":"video","input":"C:/video/episode.mkv"}
{"v":1,"op":"extract","id":"42","input":"C:/audio/mix.wav","sounds":["bass + guitar","without rain"],"output_dir":"C:/audio/results/42"}
{"v":1,"op":"cancel","id":"42"}
```

- `ping` and `version` return a result with `status: "ok"`, `version` and `protocol_version`, including while an extraction runs.
- Start the worker with `--probe-only` to use `probe` without loading inference libraries or models. It inspects a local video with FFprobe and returns the selected stereo stream's codec, sample rate, channels, bit depth and duration in samples under `audio`. Missing values are null. An unresolved selection returns `audio: null` with a reason. An unreadable input returns an error with a code and message.
- `extract` accepts one local input and 1–12 nonblank Japanese or English queries. Queries can combine sounds, specify a time range or request removal. Equivalent requests are deduplicated. A concurrent extraction returns an error with `code: "busy"`.
- `cancel` requests cooperative cancellation for the active job with that ID. The extraction result reports the outcome. A cancel for an inactive ID is ignored. The worker completes an accepted job if the parent closes stdin and leaves stdout available.
- Progress includes the job ID and `phase`. Depending on the phase, it can also include a provider name, byte counts, GPU wait state or completed inference blocks.
- An extraction emits a terminal result with `status: "ok"`, `"cancelled"` or `"error"`. Errors include `code` and `message`. A successful result includes `input_sha256`, `items` and `provenance`. Provenance identifies the recipe, verification policy and the model files and engines exercised.

```jsonl
{"v":1,"type":"progress","id":"42","phase":"separating","provider":"bs-roformer-sw-6stem"}
{"v":1,"type":"result","id":"42","status":"ok","input_sha256":"...","items":[{"text":"bass + guitar","status":"done","files":["01-bass-guitar.flac"],"route":{},"decision":{}}],"provenance":{"recipe_id":"...","engines_used":{}}}
{"v":1,"type":"result","id":"42","status":"cancelled","items":[]}
{"v":1,"type":"result","id":"42","status":"error","code":"model_unavailable","message":"Cannot read registered asset ..."}
```

Item `status` is `done` for an exported file, `none` for verified absence, `held` for an unresolved extraction or removal, or `unsupported` for a query the parser cannot route. Verified removal subtracts confirmed target estimates in the requested range. If the target is absent, a successful removal can return the source audio as a derived result with `removal_status: "unchanged"`.

Supply an absolute, **currently nonexistent** `output_dir` whose parent already exists. The worker uses a private sibling scratch directory and writes the full-length source-rate FLACs there. After checking the original input hash again, it renames the complete output directory to `output_dir` in a single operation. Item paths are relative to that directory. A cancelled or failed job before the rename leaves it absent. Cancellation after the rename returns the completed result. Cancellation checks run between provider blocks and other safe boundaries. A provider call already in progress can delay the terminal event.

A renamed directory can be empty when no item produced audio. The worker reports the FLAC PCM subtype and any power-of-two gain reduction for headroom on each exported item. Input files are opened read-only.

## Verification scope

The tests use synthetic audio and injected provider outputs. They cover protocol round trips, isolated stderr, cancellation, failed publication preparation, held versus absent, verified removal, unchanged inputs, local model pins and MSST output layout. Real model inference, GPU execution and performance beside playback require a separate verification run.

