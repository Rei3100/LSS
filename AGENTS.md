# Engineering Entry (working name: audio-next)

The product name is not decided. `audio-next` is the working name of the repository and folder; the display name is read from `product.json`, and `docs/dev/RENAMING.md` describes a later rename.

## 1. Purpose

One local Windows application in which the owner can do every audio-related activity: play and manage a music library, edit waveforms, tag and choose artwork, keep listening history and discover music, acquire, upsample and restore, separate and extract wanted sound (including unreleased music from finished video), compare versions and parts, and build new listening versions. The aim is the strongest such software that today's technology, architecture and research allow. More capabilities are welcome; integration means that no information, re-entry, waiting or file hand-off is lost between them. The owner states purposes and ideas; technology, architecture, order, UI and ordinary improvements are decided by the developing agents, including useful features nobody asked for.

## 2. Product promises

- Original files are never modified. Derived results keep their provenance and recoverable revisions; newer is not automatically better, and nothing replaces a result silently.
- Audio and personal data stay on this machine. Audio is never sent to an external analysis, judging or separation service. Each external lookup or download uses a separate, visible permission.
- Work, song, recording, release, file and derived version are different identities. A title, tag or fingerprint match alone never merges or deletes material.
- Represent UNKNOWN, ABSENT, HELD and INVALID separately. Keep the selected version, accepted audio and its recoverable history available alongside newer results.
- Process only media within the user's request. Resume recorded requests after restart and preserve the local/offline path.
- Listening is not interrupted by work: heavy processing runs beside playback, and results wait until they are wanted.
- The owner's own preferences are learned for the owner and never become defaults that rewrite another user's library.
- Quality, speed, lightness and ease of use are pursued together; performance is measured in the user's time and in the load on the whole PC, not only in compute time.

## 3. Wanted sound from finished media

- Finished-video BGM extraction and its evaluation use the finished 2ch stereo mix. The extraction route excludes surround channels, M&E and centre-channel extraction.
- A single episode and occurrence must work independently of repetition and official references. Preserve wanted singing and choir. Released music is an identity and redundancy decision (`docs/PRODUCT.md` §5).
- A matching fragment supports only its own verified span. Reserve EXACT for a verified whole span and preserve unknown wanted material.
- In normal use the product chooses and runs the extraction route autonomously, including offline operation with installed models.
- Give a cue a song-like provisional title in the manner of the work's official titles, using the observed scene and the music. Keep observation apart from inference. Sound alone never invents a scene event. A verified official title takes precedence and a revision applies to all occurrences of the same musical identity.

## 4. Where things are

Authority: the running implementation, then this repository's documents, then reproducible Evidence, then private notes.

- Product capabilities and their order → `docs/PRODUCT.md`
- Architecture and technology decisions → `ARCHITECTURE.md`
- CI, review and publication → `docs/dev/CI.md`, `gates/README.md`
- State and deployment → `docs/dev/DATA_LIFECYCLE.md`
- Development procedure, delegation and stop conditions → `.agents/skills/dev-loop/SKILL.md`

Private material lives outside the repository and is named only by environment variable: `DEVENV_PRIVATE_ROOT`, formerly `LSS_PRIVATE_ROOT`, which the gates still read (notes, progress, research briefs, archive). The resume entry is `env-build/PROGRESS.md` under it.

## 5. Development flow

- Use the applicable S0–S6 stage in the private construction plan. Product capability work starts at S5. Select the usable capability before breaking it into drafting and verification tasks.
- One unit of work has one purpose, its own worktree and branch, a falsifiable check, an independent review by the engine that did not write it, and a short record (Checked / Not checked / Rollback / Implementation engines).
- Verification is the smallest set that can change the next action. What cannot be measured is recorded as UNRESOLVED; no plan or hand-off requires listening.
- Add a tool, gate or document only when an observed problem needs it, with the problem, the reason it is needed now and its end condition written first.
- Code, Evidence and internal docs are English. Chat with the owner is Japanese.

## 6. What this repository never contains

Source audio or video, model weights, Evidence payloads, state, private paths, account names, e-mail addresses, cookie or credential locations, or the titles of works in the private test material. `gates/public_guard.py` checks each candidate. New paths require content, rights and privacy review under `.publish-allow.json`. The owner authorizes publication.

## 7. Delegated operations

Schedule integration of the agent's own pull request and deploy locally with rollback only through the applicable gates and permissions. Integration, deployment and the catalogue's selected version are separate decisions.

## 8. Machine manners

Never pop windows over the owner's desktop: background jobs run hidden, UI checks run on a hidden desktop, GPU jobs take the shared GPU lease. Discover live paths before modifying anything.

## 9. Report

Short: what got better for the owner, before/after on a named population, change identities (commit, executable, Evidence path), what is still wrong, what comes next.
