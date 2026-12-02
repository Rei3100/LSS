# Product capabilities

This is the capability map of the product. It lists what the product does or will do, why it matters to the owner, how mature the technology is, and the order of delivery. It is not a closed list: capabilities nobody asked for are added when they reduce the owner's time or stress. Each row names the owner's intent separately from the developers' hypothesis.

Status: `live` (in a deployed build), `building`, `next`, `planned`, `research` (technology not yet good enough or not yet measured on this machine).

## 1. Principles that every capability follows

- One asset model under everything: work, song, recording, release, track, file, region (time range), derived version and its provenance are separate identities. Every capability reads and writes the same identities, so a selection made in one screen opens in any other without re-entry.
- Originals are read-only. Tag corrections, regions, edits, chosen versions and processing results live in the catalogue or in derived files. Export writes new files and records the settings used. Users can choose audio and image formats based on sound or image quality, file size and compatibility with the intended use.
- Observation, inference and external fact are stored apart. UNKNOWN is shown as unknown with what would settle it.
- Listening is never interrupted by work. Heavy jobs run beside playback, record their inputs and settings, survive restart, and finish only when the output is stored and registered.
- External lookups, downloads and submissions are explicit, visible permissions. Audio never leaves the machine for analysis.
- Each user can follow the system appearance or choose a light or dark theme. The application saves the choice locally for that user.

## 2. Capability map

Value and reach are 1–5 judgements (value = time saved or new activity enabled; reach = frequency and use by other capabilities). They order the work; they are not measurements.

| # | Capability | Replaces / enables | Value × reach | Technology (first choice) | Maturity | Status |
|---|---|---|---|---|---|---|
| 1 | Library, playback, queue, search | foobar2000 daily use | 5×5 | Rust core, WASAPI (shared/exclusive), Symphonia + FFmpeg decode, SQLite + FTS5 with a short-query path | mature parts | building |
| 2 | Import of files, folders, ZIP, video | manual unpacking and sorting | 5×5 | content hash, container probing, relation inference (album, discs, booklet, live set) | mature parts | building |
| 3 | Open the same song, region or version in every screen | lost context between tools | 5×5 | shared identities and region links in the core | design | building |
| 4 | Recording identity and version grouping | duplicates, "which version is this" | 5×5 | File hash, Chromaprint, local landmark fingerprints (audfprint-style), cover/version embeddings later. From a recording, users can browse its work, the scenes where it occurs and contributors by credited role. Keep the evidence for each credit and show which links are missing or unverified. | mature / research | next |
| 5 | Tags, file names, artwork in bulk | Mp3tag, image tools | 5×5 | TagLib-class reader, mixed-value bulk editor with keep/replace/delete, preview before apply. Compare local images and images found through explicitly approved lookups at equal zoom, with each image's source and estimated detail visible. Keep the edition's artwork and its provenance alongside the artwork selected for listening. | mature | next |
| 6 | Wanted-sound extraction (music, vocals, stems, BGM from finished video) | old LSS | 5×4 | Python inference worker: Mel/BS-RoFormer, SCNet, MDX23C, dialogue/music/effects separation (Bandit-class), text-queried separation (SAM Audio) | research-grade, proven in old LSS | next |
| 7 | Same-place A/B comparison with loudness matching | manual seeking between files | 5×4 | offset estimation, beat/DTW alignment, EBU R128 matching | mature parts | next |
| 8 | Live recordings split into songs, MC, applause | listening through to cut by hand | 5×4 | speech/music segmentation, event tags, known-song fingerprints, boundaries as editable candidates | research parts | planned |
| 9 | Local listening history and preferred versions | Last.fm | 4×5 | local scrobble store, import of external history, optional sync | mature | planned |
| 10 | Acquisition with source, chapters, subtitles kept | yt-dlp GUIs, YouTube Music tools | 4×5 | yt-dlp as an explicit, permissioned job | mature, external terms | planned |
| 11 | Local repair with before/after | Audacity repair, RX-style work | 5×4 | Declip, click/hum, denoise, MP3 artefact repair (Apollo-class), separate-then-repair. Recommend repairs that keep the musical qualities the owner values, including a distinctive arrangement or performance. | mixed | planned |
| 12 | Listening versions built from existing material | not done today | 5×4 | Stems + alignment + time-stretch, gain, crossfade. Use the same musical criteria when recommending a listening version. Record the provenance of each part and save deliberate rearrangements as separate derived versions. | mature parts | planned |
| 13 | Per-song loudness and EQ, output-device correction | foobar2000 DSP | 4×5 | ReplayGain/R128 analysis, parametric EQ, convolution per output | mature | planned |
| 14 | Waveform and spectral editing, regions, labels | Audacity | 4×4 | multi-resolution peak cache in the core, region model shared with extraction | mature | planned |
| 15 | Similarity search and recommendation inside the owner's library | forgetting what one owns | 4×4 | music embeddings + vector index, re-ranked by local history | research | research |
| 16 | Beat, bar, key, structure analysis | — | 4×4 | Beat This!, key/chord DSP, structure segmentation | mature / research | planned |
| 17 | Lyrics and MC search by word | — | 4×4 | Whisper-class ASR on separated vocals, forced alignment when lyrics exist. Link searchable words to the recording, version and interval where they are heard. Record singer assignments for each interval with their sources or mark them as inferences, and leave uncertain assignments open. | research for Japanese singing | research |
| 18 | Scene-based provisional titles for unreleased BGM | — | 5×3 | scene cuts, subtitles/OCR, local vision-language model, official title replaces provisional | research | planned |
| 19 | Resampling and high-frequency completion with listening comparison | PGGB, DSRE | 4×3 | libsoxr/r8brain offline jobs; AudioSR/FlashSR-class completion | mature / research | planned |
| 20 | Artwork upscale and conversion | image upscalers and converters | 3×4 | Real-ESRGAN/APISR-class upscale, ImageMagick-class conversion, original kept | mature | planned |
| 21 | Verified copy and library relocation | FastCopy | 4×4 | copy, verify by hash, then switch the catalogue reference | mature | planned |
| 22 | Practice mode: loop, slow down, solo a part | — | 3×3 | A–B loop, time-stretch, stem mute | mature | planned |
| 23 | Integrity checks and backup matching | — | 3×3 | FLAC verify, stored hashes | mature | planned |
| 24 | CD rip with accurate-rip check | EAC | 3×2 | rip log linked to the release version | mature | research |
| 25 | Generation and in-filling (short gaps, alternative arrangements) | — | 3×2 | local music generation models, always marked as created, never as original | research | research |

## 3. Delivery order and why

The product foundation comes before individual capabilities: the structure that lets one application do everything the owner wants with audio. Existing tools (the old LSS, DSRE, yt-dlp front ends and similar) are material: a part is taken over only where that is less work and sound; everything else is built here.

1. **Library, playback and import (rows 1–3).** Everything else stands on the asset model and on daily use; a product the owner opens every day is the place where every later capability is reached.
2. **Tags and artwork, recording identity (rows 4–5).** They improve every library view and are needed before versions can be compared.
3. **Wanted-sound extraction (row 6).** The old LSS separation code and its results move into the inference worker; the extraction screen works on regions from the library and from video.
4. **Comparison and live splitting (rows 7–8).** They make versions and long recordings usable.
5. Then the remaining rows by value × reach, re-ordered whenever new technology or the owner's new intent changes the scores.

## 4. Owner intent kept separate from hypotheses

Owner intent (stated): all audio activities in one application; replace the current tools; enable activities the owner avoids because they are tedious; any input accepted; music understood as relations; listening versions created; the original purpose of extracting music from finished video kept; artwork quality taken seriously; listening and work time separated; quality, speed, lightness and UI pursued together; decisions delegable with visible reasons; results improve later but never change silently; unresolved parts shown honestly; the owner's preferences never become other users' defaults.

Judge typography, layout and visual finish together with how long tasks take, how much attention they demand and how easy they are to complete. A restrained visual style is suitable when the interface feels considered and helps users with the task at hand.

Developer hypotheses (to be measured): the technology choices in the table, the value × reach scores, and the delivery order.

## 5. Released music in extraction

- What decides extraction is whether the wanted recording is already available as the same clean recording, not whether it has vocals, played in an opening or ending, or has a soundtrack-like title.
- A program usage made only of a released recording is that recording, however the program edited it: a section, shortened, cut and rejoined, looped, faded or reordered. The product identifies it, records which parts of the release were used, and reports it as released and not extracted.
- Material the release does not contain keeps its extraction value: program-only intros, outros and bridges, partial replacements, altered mixes, versions with a part muted or added, reprises, vocal variants, alternate performances, layered unreleased cues and any unresolved region.
- A shared motif with a changed arrangement is related, not the same recording. A partial match is a fact about its own span only.
- Two pieces sounding at once, or a crossfade or medley from one into another, are two musical identities, never one cue.
- Repetition within a program fixes a cue's extent and where to extract it from; it is not evidence that the recording is wanted music.
