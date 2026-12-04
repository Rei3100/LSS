# Integration and local deployment have separate gates

## Decision

CI decides whether a change can integrate into `main`. Local deployment uses
a separate gate that verifies the integrated source, the candidate bundle, and
its approved acceptance receipt before switching the selected release. Rollback
uses a retained, approved bundle. See the [CI guide](../dev/CI.md) and
[deployment gate](../../gates/deploy_gated.py).

## Why

CI checks source changes and review evidence. Changing the installed application
also requires evidence about the exact executable, worker, and models selected
together. The separate deployment decision lets development continue while the
user keeps a working installation and a way to restore it.

## Options considered

- Deploying whenever CI passes skips the acceptance checks tied to the local bundle and can put an unverified application into use.
- Requiring deployment acceptance for every merge makes source integration depend on local packaging and acceptance, even when no installation change is needed.

## When to reconsider

Reconsider how the two gates exchange evidence if CI can verify the exact bundle
that the local gate selects, including its acceptance receipt and rollback
identity.
