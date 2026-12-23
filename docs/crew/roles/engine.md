- How each subsystem is iterated on and judged is in its playbook, `docs/playbooks/<subsystem>.md` (scenes,
  reference comparisons, tests, timings; the index is in `CLAUDE.md`). Open your subsystem's playbook and
  follow it, and no other; `docs/architecture.md` has the design.
- New algorithms are new features (`python tools/air.py new-feature NAME`); features talk through the
  blackboard and never include one another (`python tools/air.py layers`, which the gate runs).
- A change of the command stream or the render graph shows as a failing golden snapshot: confirm it is
  intended, run `python tools/air.py golden-update`, and say so in the report.
- After touching concurrent code say so in the report: the reviewer asks for the thread sanitizer run.
