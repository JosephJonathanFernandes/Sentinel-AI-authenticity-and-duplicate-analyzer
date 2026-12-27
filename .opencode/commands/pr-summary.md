---
description: Summarize current branch changes, verification evidence, and risks for a PR
---

Prepare a concise PR summary for the current Sentinel branch. Base ref or extra focus from the user: $ARGUMENTS (default base: `origin/main`).

Use read-only git commands such as `git status --short`, `git diff --stat <base>...HEAD`, `git log --oneline <base>..HEAD`, and `git diff <base>...HEAD`; read changed tests and documentation files as needed. Do not modify files.

Include:

- **Summary** — what changed and why.
- **Changes** — grouped by area (core, database, API, UI, forensics/AI, tests, docs).
- **Verification** — commands actually run in this session and their results; never claim a command that was not run.
- **Risks / limitations** — schema compatibility (no migrations), model/data caveats, untested paths, or pre-existing lint baseline impacts.
- **Follow-ups** — only concrete remaining work.
