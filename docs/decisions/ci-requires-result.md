# CI requires a single aggregate result

## Decision

Require the `result` check for integration. The workflow always evaluates it.
The aggregator derives the required jobs from the event and the change class
computed from the diff. Every required job must report `success`. See the
[workflow](../../.github/workflows/ci.yml) and [aggregator](../../scripts/ci.py).

## Why

Documentation changes and main pushes need a different set of jobs from pull
requests that change product code or protected mechanisms. One required check
applies those rules consistently across integration routes. A missing, skipped,
or cancelled required job fails the aggregate result.

## Options considered

- Requiring conditional jobs individually leaves GitHub to interpret skipped jobs, which can appear successful even when a required test or review never runs.
- Filtering the entire workflow by path can leave the required check pending indefinitely when the workflow never starts.

## When to reconsider

Reconsider if GitHub can enforce a required job set derived from the diff and
event, and can fail integration when one of those jobs fails to run.
