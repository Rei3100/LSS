# Decision records

Write a record when a decision is hard to reverse, someone could reasonably
undo it without knowing the reason, and the decision follows an actual comparison
of options. Keep one decision per file. Use a short, unnumbered title and a
descriptive file name.

Each record uses four sections in the present tense.

- **Decision** states what the project does and links to the code or policy that implements it.
- **Why** explains the tradeoff that makes the decision worthwhile.
- **Options considered** names the other options and explains why each falls short.
- **When to reconsider** names the condition that justifies comparing the options again.

Add or rewrite the record in the same PR as the change it describes. Keep the
current decision in the file and leave dates and superseded versions to Git
history. Keep undecided ideas, one-off data cleanup, and development diaries
outside this directory.
