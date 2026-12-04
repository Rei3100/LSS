# Independent review uses no repository secrets in Actions

## Decision

Actions uses the short-lived, read-only `github.token` to fetch review evidence.
The trusted review policy currently uses local independent review records for
B/C pull requests. The gate checks the base, reviewed head, and B/C diff digest,
and requires a completed record from an independent engine for each implementation
engine and resolution of all blocking review threads. A reviewed ancestor is
eligible only if the changes since review are class A. The gate also supports
Codex GitHub reviews with verified bot identity and a matching receipt. In that
mode, Codex-authored changes also require an independent Claude record. See the
[workflow](../../.github/workflows/ci.yml), [review policy](../../.github/review-policy.json),
and [review gate](../../gates/review_gate.py).

## Why

Review evidence needs to apply to the diff being integrated, including after a
change of base or implementation handoff. Local records catch omitted reviews.
Because the same account can post the records, they offer no protection against
forgery. Keeping repository secrets out of Actions removes a credential that a
modified workflow could otherwise expose.

## Options considered

- Running a reviewer in Actions with a stored account credential exposes that credential to workflow changes and public logs.
- Checking only that a review comment exists lets outdated or incomplete reviews count.
- Requiring a CODEOWNERS approval blocks a single maintainer from integrating their own pull requests.

## When to reconsider

Reconsider the active review mode when real Codex GitHub reviews reliably provide
the identity and completion data the gate verifies. Reconsider an Actions-hosted
reviewer if the platform can confine credentials to the trusted workflow without
exposing them to pull request code.
