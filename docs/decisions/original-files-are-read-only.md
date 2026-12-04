# Original files are read-only

## Decision

Treat imported media as read-only. The catalogue stores observed tags and source
references in its database. Extraction reads the source, writes to a separate
output directory, and registers derived items with provenance. See the
[catalogue](../../crates/an-core/src/catalogue.rs) and
[extraction runner](../../crates/an-core/src/extraction/runner.rs).

## Why

The original bytes remain available for playback, verification, and later
processing as tags and derived versions change. The catalogue can keep the
source identity and associate multiple results with it.

## Options considered

- Writing tags back in place makes other tools see corrections immediately, at the cost of changing the original bytes and their content hash.
- Replacing the source with a processed version saves space, at the cost of losing the input needed to compare or reproduce the result.

## When to reconsider

Revisit how corrections are shared if another tool must read them. Compare
sidecar metadata and exporting a separate tagged file while preserving the
original.
