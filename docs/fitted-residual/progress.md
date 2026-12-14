# Fitted residual preconditioner progress log

Newest entries at the bottom. One entry per task, in that task's pull request, using this
template:

```
## YYYY-MM-DD: <ID> <title>
- Done:
- Tests:
- Checks: ran …; pending …
- Decisions: none, or D… signed off; questions for sign-off …
- Review: plan review (blocking items fixed); code quality APPROVE or BLOCKED → APPROVE (rounds, blockers fixed, findings left as follow-ups)
- Existing outputs: unchanged bit for bit (how shown), or not touched
- Follow-ups:
```

## 2026-12-14: Proposal and roadmap
- Done: `docs/design/fitted-residual-preconditioner.md` draft 0.1 (#285, 2026-12-11), now
  draft 0.2 with the sign-offs and D9's change; this roadmap. D0, D1, D4 and D7 signed off
  by the author 2026-12-14, as recommended; D9 changed from the draft: F0 runs right after
  the main line's CK0.2, and the track pauses after F0.
- Tests: none.
- Checks: none (docs).
- Decisions: D0, D1, D4, D7 signed off; D9 signed off as changed; D10 (where a data-fitted
  map is used) added, open until after F0's gate and the main line's CK0.3; D2, D3, D5, D6
  and D8 open (F1, F2).
- Existing outputs: not touched.
- Follow-ups: CF0.2's two open questions (the author, 2026-12-14), for D10.
