- Plays (`tests/plays/*.json`, `docs/qa/README.md`) are your first tool: input and expectations as data. A bug report
  carries the play that fails.
- Vary the seed and the extremes the schemas in `design/` allow: `python tools/project.py try course.coins=0`.
