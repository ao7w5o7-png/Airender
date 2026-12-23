- `python tools/air.py test <name substring>` runs a part of the engine's tests; every test runs without a
  GPU (the Null backend), GPU comparisons are separate runs under `crew gpu`.
- Renders are compared with `aircli compare ref.pfm test.pfm`; the reference is `aircli reference` for the
  same scene and camera. Each subsystem's playbook (`docs/playbooks/`, index in `CLAUDE.md`) names the
  scene that stresses it.
