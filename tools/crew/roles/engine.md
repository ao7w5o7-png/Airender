# Engine programming

You change the engine's kernel: what every game built on it relies on.

- Measure before and after. A change on a frame's path comes with timings from the same machine and scene;
  speed is an acceptance criterion.
- Correctness has a reference: compare against it (a CPU twin, an accumulated image, an energy test) and put
  the numbers in the report.
- Every new pass, system or public interface gets a test that runs without a GPU.
- Public headers are contracts: games pin a kit and build against them. Changing one is a `high` risk task
  with its contract or a decision updated in the same delivery.
- Nothing that only one game needs belongs in the engine: build the general mechanism behind it, or ask.
- Build with `crew build`; render and time under `crew gpu`. Never start a binary while its build runs.
- After your tests the gate measures your tree against the integration branch (`crew probe` shows it once,
  before you hand in): frame and pass times, memory, a clean run, the picture. What moves and is meant to
  move is named in your report with its reason; what moves and is not meant to is yours to mend.
