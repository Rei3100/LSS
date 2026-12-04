---
name: decision-record
description: Write or update a decision record when a repository change settles a hard-to-reverse choice after comparing options.
---

# Decision records

Write a record only when the decision is hard to reverse, someone could
reasonably undo it without knowing the rationale, and the team has compared
actual options.

Use one descriptively named Markdown file per decision in `docs/decisions/`.
In the present tense, state the decision, explain why it works here, describe
the other options and why they fall short, and say when to reconsider.
Link to the code or policy that implements the decision.

Add or rewrite the record in the same PR as the decided change. Let Git retain
earlier versions. Keep one-off data cleanup, undecided ideas, and development
diaries outside the decision records.
