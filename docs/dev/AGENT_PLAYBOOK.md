# Agent playbook

## Start and continue

Read `AGENTS.md`, the relevant owner document and the private construction plan. Run `python scripts/whatsnext.py` to find the worktree, current revision and resume headings. Use `python scripts/env_check.py` to check the development environment on an authorized machine.

Follow the development loop and local drafting guidance in the project Skills. Give each unit a usable outcome, a check that can change the next action, and an independent review. Track the current revision, the responsible engine, the result and the next command in the existing private record.

When new handoff material arrives, check it against decisions already made and the repository's current behavior. Summarize the relevant intent in the appropriate record and cite the source there in a form that keeps identifying details private. Keep the original material private and draft issues for gaps that development can address.

## Run background jobs

Use `scripts/hidden_run.py` with a private log and launch receipt. Use `scripts/gpu_run.py` for development work that needs the GPU and does not already acquire the shared mutex. Run the separation worker directly. Development jobs can continue with CPU checks while a product job owns the lease.

## Verification

The relevant commands are in `docs/dev/CI.md`. Use the packaged acceptance harness on a hidden desktop when the decision depends on the packaged application. Keep acceptance and implementation records with the current work.

When a development or publication choice calls for comparison, review comparable implementations, official guidance and findings already on record. Record why the chosen approach fits and what evidence would warrant revisiting it.
