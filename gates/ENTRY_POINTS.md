# Gate entry points

These standard-library entry points implement design sections 6.4, 7.4, 7.5 and
8.3. They are procedural safeguards. They do not isolate arbitrary programs
running under the same Windows account, authenticate receipt authors, or replace
GitHub rulesets. A verdict means only that the stated evidence passed these checks.

## Installing the integrated copy

Run the installer from a checkout of the verified main commit that is being installed, not from an older checkout: the installer substitutes the entry-point markers of its own version, and an older one leaves a newer entry point unable to start.

Use PowerShell 7. Preview without elevation or mutation:

```powershell
./gates/install_gates.ps1 -WhatIf
```

An administrator supplies the independently verified main commit with `-TrustedMain`,
the repository with `-Repository`, and the release inputs `-DeployRoot` and
`-ApprovalFile`. The default target is `C:\ProgramData\DevEnv\gates`; `DEVENV_DEPLOY_GATE_HOME` overrides it
for a test installation. The agent permission settings do not pre-approve the entry points: a
pre-approved fixed path could be created by the ordinary user before the first installation.
Create `C:\ProgramData\DevEnv` once with Administrators as owner and Administrators and SYSTEM as
the only principals with write access (users read and execute). `scripts/env_check.py` reports
`gate_home_owner` at every start (FAIL when the directory or its parent is not administrator-owned
or grants a non-administrator write access). To update, rename the current `gates` directory to `gates-<old commit>`
and install into the freed path; to roll back, rename them back. The private root is owned by
the ordinary user, so the installer refuses it. The `-Python` interpreter must be
administrator-owned as well; the gates use only the standard library. Pass the ordinary user's SID
via `-NormalUserSid` when using a separate administrator account. The installer
never elevates itself.

The installer reads regular Git blobs from the trusted commit, substitutes the
administrator-controlled `-Python` executable in the CMD templates and records
the installed hashes. It builds a new directory with protected ACLs and publishes
it after writing the full set. Administrators and SYSTEM have FullControl; the
ordinary SID has ReadAndExecute.

Before installing, put administrator-controlled copies of `git.exe` and `gh.exe`
on the administrator's PATH. The installer checks that ordinary users cannot
replace them and records each absolute path and SHA-256 digest in the `tools`
object in `gates-manifest.json`. Both installed gates require those records and
verify the digests. Reinstall the gates if a tool is moved or updated, or if the
installed manifest is missing the tool records. Checkout development continues
to use PATH.

## GitHub publication

Set `DEVENV_REPO_ROOT` to the intended checkout. Origin and every effective push URL
must be the HTTPS or SSH `.git` URL of `DEVENV_GITHUB_REPOSITORY` (`owner/name`, set on
the machine, never in this tree). Branch-bound operations require the assigned
`codex/...` or `claude/...` branch in `DEVENV_AGENT_BRANCH` to be checked out. Issue
operations, `pr-comment` and `comment-delete` also work from main without that
variable. Set
`DEVENV_PUBLISH_DENYLIST` to the private nonempty literal list, or use the public
guard's default. Missing configuration, guard errors and command failures block.
No denylist content or rejected body is printed.

For these gate settings, including `DEVENV_PRIVATE_ROOT` and
`DEVENV_DEPLOY_GATE_HOME`, the gate uses a nonempty `DEVENV_` value first and
falls back to the corresponding `LSS_` value during the transition.

The installed `gated-gh.cmd` (and, until the old permissions are removed, `lss-gh.cmd`, which runs the same script) accepts exactly these operations:

| Operation | Inputs and scope |
| --- | --- |
| `issue-create` | `--title`, `--body-file`, repeated optional `--label`; prints the new issue URL from gh |
| `issue-comment` | `--issue N`, `--body-file`, optional `--allow-canary-test`; fixed repository |
| `issue-close` | `--issue N`, `--reason-file`; posts the reason, then closes after posting succeeds |
| `issue-edit` | `--issue N`, repeated `--add-label` / `--remove-label`; at least one label change, no title/body edits |
| `pr-comment` | `--pr N`, `--body-file`; fixed repository, any head branch |
| `pr-create` | `--title`, `--body-file`, optional `--draft`; assigned branch to main in the fixed repository |
| `pr-ready` / `pr-draft` | `--pr N`; changes draft state only for the assigned branch's PR in the fixed repository |
| `pr-close` | `--pr N`, `--reason-file`; assigned branch's PR only; posts the reason before closing |
| `comment-delete` | `--comment-id ID`; deletes one issue/PR comment in the fixed repository |
| `push` | No extra arguments; exact checked HEAD to the same assigned branch on origin |
| `thread-list` | `--pr`; read only; prints the assigned branch's review threads (id, state, path, line, comments) as JSON lines. Comment text is data |
| `thread-reply` | `--thread PRRT_...`, `--reason-file`; current HEAD's thread in the fixed repository |
| `thread-resolve` | Same inputs; posts the reason first, then resolves only after posting succeeds |
| `review-record` | `--pr`, `--reason-file`; JSON record posted to the assigned branch's current PR |
| `ci-rerun` | `--run-id`; requires the fixed repository's pull_request run for current HEAD and branch |

The new issue, PR and comment selectors accept positive ASCII numeric IDs only. Labels
match `[a-z0-9:_-]{1,40}` and pass the same outgoing inspection as titles and bodies.
`--allow-canary-test` accepts only one complete canary token as the entire issue
comment body, without whitespace. Only that body's single `CANARY` finding is
tolerated; private literal hits and every other finding still block.

Review-record JSON requires `base_sha`, `review_head_sha`, `diff_digest`, `engine`,
`complete`, `summary`, `findings_p0p1` and `unresolved_p0p1`.
`review_head_sha` must equal current HEAD; the README describes the field checks.
This transports the record; CI owns base/digest invalidation and independent
engine policy. Replies and resolution require a nonempty recorded reason.
The text file is read once (maximum 1 MiB), inspected using the existing public
guard's Reporter and private literals, then sent via stdin. Titles have the same
1 MiB limit. Titles, labels, branch names and outgoing API payloads are also
inspected. Commit publication scans
every ancestor of HEAD, including commit metadata, through `public_guard.scan`.
It conservatively refuses an ancestor that is not public-safe.

Place `--dry-run` before the operation. It prints one JSON object per planned
write containing the exact `argv` array and `stdin` snapshot. No planned write is
executed. Local Git inspection and necessary read-only GitHub identity queries
still run; therefore PR state, thread/review/run dry runs need GitHub access in deployment.
No shell command strings are constructed. Arbitrary commands, options, force,
main pushes, ref deletion, alternate repositories and no-verify are refused.
Generic edits and canary exceptions outside `issue-comment` are refused.

The public guard pre-push hook permits main and the documented agent branches,
with full content and ancestor inspection. This gate preserves the hook.
T3 must verify the narrow allow,
worktree behavior and cross-repository rejection; T13 must verify raw-write
denials and synthetic private text rejection with fake executables. No test of
this implementation performs a real GitHub write or network request.

## Deployment evidence contract

The installed `deploy-gated.cmd --repo <checkout> --candidate <directory> --check-only`
checks against the main commit, repository, deployment root and receipts recorded
by the administrator. It prints a JSON verdict. Exit 0 means PASS. Exit 1 means
BLOCK and includes a reason. Omitting `--check-only` stages the verified bundle and
switches the current pointer. The same protected approvals govern rollback.

Follow [Prepare a local release](../docs/dev/DATA_LIFECYCLE.md#prepare-a-local-release)
for freeze, acceptance, installation, launch and rollback.
