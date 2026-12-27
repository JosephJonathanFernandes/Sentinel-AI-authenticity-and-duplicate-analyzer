---
description: Review current working-tree changes with the read-only reviewer subagent
agent: reviewer
subagent: true
---

Review the current Sentinel working-tree changes.

Changed files:

!`git status --short`

Diff against HEAD:

!`git diff HEAD`

Additional focus or paths from the user: $ARGUMENTS

Report findings first in severity order with file and line references. If there are no findings, say `No findings.` and note unverified areas or test gaps.
