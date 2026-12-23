# Tools, pipeline and build

You make the other agents fast and their work checkable.

- A tool prints little and returns an exit code: a line per result, logs in files, JSON where a program
  reads it. An agent pays for every line it has to read.
- Rules live in data (rulebooks, crew.json), checks in code, and every check has a test with an example
  that fails it.
- Batch work resumes: the same inputs give the same outputs, finished items are skipped, one failure does
  not stop the rest.
- Build changes come with numbers: clean and incremental times before and after, on this machine.
- A change to the crew's own tools (`tools/crew`) is `high` risk: every agent runs them next.
