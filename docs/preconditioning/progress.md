# NTK preconditioning progress log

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
- Done: `docs/design/ntk-preconditioning.md` draft 0.1 (#285, 2026-12-11), now draft 0.2
  with the sign-offs; this roadmap. D0, D1 and D6 signed off by the author 2026-12-14, as
  recommended.
- Tests: none.
- Checks: none (docs).
- Decisions: D0, D1, D6 signed off; D2–D5 and D7 open (K1, K2).
- Existing outputs: not touched.
- Follow-ups: CK0.1's scope adds the sampling methods of (ii) (the side track's CF0.2,
  question (ii)); the side track's F0 starts when CK0.2 is merged.

## 2026-12-14: CK0.1 Literature check
- Done: a reading note per reference of both proposals (18 notes; 11 main line, 7 side
  track), about 40 further papers, the closest prior work, the answer to the side track's
  CF0.2 question (ii), and twelve corrections for K0's gate, in
  `docs/preconditioning/tasks/CK0.1.md`. Closest prior work: D-NGD (Jnini and Vella, TMLR
  2025) for the main line, a Nyström-preconditioned dual solve on PINNs; Wen, Mishra and
  Zeinhofer (arXiv 2609.36216) for the side track, a multigrid-preconditioned residual loss,
  Adam only. No hierarchical preconditioner of a dual system or of a neural operator's NTK,
  and no hierarchical fit from fixed pairs, was found.
- Tests: none (docs).
- Checks: none run (docs only; CI's `changes` job skips the Rust jobs).
- Decisions: the author, 2026-12-15: yes, CK0.3 also measures κ of K + λI under a Nyström
  preconditioner (reference D-NGD), beside C1, C2 and C3, as an input to D3 (the question
  this task put; CK0.3's roadmap line). D3 stays open.
- Review: plan review PASS, no blocking items (four wording findings fixed); code quality
  not run (docs only).
- Existing outputs: not touched.
- Follow-ups: the corrections into both proposals at K0's gate (roadmap, K0's gate line);
  the side track's CF0.2 question (ii) points at the answer (its roadmap).
