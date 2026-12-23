- `tools/air.py` is the entry to everything: keep its commands' output short and their exit codes true.
- The crew's tools (`tools/crew`) and the content harness (`tools/content`) have their tests in
  `tools/tests`; the gate runs every file there in parallel. A new check comes with a test that fails it.
- What ships in a kit is `kit` in `crew.json`: a tool that content roles run from a kit must not import
  anything outside what the kit holds.
