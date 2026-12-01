# MATRIX repository operating rules

## Strict authorization boundary

- Modify only files and behavior that the user has explicitly requested in the
  current task.
- It is explicitly forbidden to make any additional change without obtaining
  the user's prior authorization, even when the change appears related, useful,
  corrective, simplifying, or necessary for cleanup.
- Do not perform opportunistic refactors, formatting, cleanup, dependency
  updates, test expectation changes, generated-file updates, or fixes for other
  failures unless the user has explicitly authorized each extension of scope.
- When an unexpected issue outside the authorized scope is found, stop changing
  that area, report the issue, and ask for authorization before modifying it.
- Reading files and running non-mutating diagnostics or tests is allowed when
  needed to complete or verify the explicitly requested work. Diagnostic
  findings do not authorize fixes outside the requested scope.
- Never stage, commit, synchronize, push, submit jobs, or modify another checkout
  unless the user has explicitly requested that action.
- Before finishing, inspect the diff and remove only changes introduced during
  the current task that fall outside its authorization boundary. Never remove or
  alter pre-existing user changes.

These rules apply to the entire repository and take precedence over convenience,
inferred intent, and unsolicited improvements.
