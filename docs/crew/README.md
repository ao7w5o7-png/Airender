# The crew: agents of several vendors building one game

This is how command-line agents of different vendors work together on the engine and on the games built
on it: who does what, how work moves from a plan to an integration branch, and what keeps it fast, safe
and consistent. The tools are `tools/crew` (Python, no dependencies); this document is their handbook.

## 1. The idea

Vendors' agents cannot talk to each other, do not share memory and are started in different ways. What
they all can do is read files and run commands in a checkout. So the crew is a protocol on that common
ground, and nothing else has to be trusted:

- **An office of files** holds the state: the board, the roster, mail, locks, an event log.
- **One command line**, `crew`, is the only way anyone changes that state. It is the same program for
  every agent and every repository: the office's own installed copy.
- **Git** carries the work: a worktree an agent, a branch a task, an integration branch a repository.
- **The harness, not the agent, checks**: gates run the builds and tests and record what passed; a
  delivery is reviewed by an agent that did not write it; only what passed both is merged.

Four rules shape everything else. The one who makes a thing does not judge it. What everyone must know
is written where the tools read it, not said in a conversation. An agent pays for every line it reads, at
every later step again, so tools print little and name files. And care follows the change: how hard it is
chooses the model that works on it, what it can break how many review it and how much evidence is asked for
(section 5, "Which model works on it" and "What a task costs").

## 2. Where things are

```
<team folder>/                     one per machine, outside every repository
  office/                          the crew's state (never edited by hand)
    office.json                    the repositories: name, integration branch, integration worktree
    roster.json  machine.json      the agents; this machine's settings (slots, CMake arguments, GPU lock)
    tasks/<ID>/                    task.json, brief.md, report.md, reviews/, gate/, items.json
    baselines/<repository>/<probe>/  what the integration branch measures: the newest four a probe
    run/                           the loop's state, the file that stops it, what the accounts have left
    mail/  locks/  log/  events.jsonl  board.html
    bin/                           the installed tools every agent runs
  wt/<agent>/<repository>/         an agent's worktree of a repository
  wt/integrator/<repository>/      each repository's integration worktree
  kits/<repository>/<kit>/         published kits (section 8)
  deliveries/<ID>/                 the program a delivery's gate built, for its reviewers (section 8)
  src/<repository>/<commit>/       a repository's source at a pinned commit, shared, changed by nobody
  out/<agent>/  tmp/<agent>/       an agent's reports, logs and temporary files
```

A repository joins by `crew init` (the first, which also makes the office) or `crew repo add`; a new one
is made from a template by `crew repo new`. Each keeps two things of its own, on its integration branch:

- `crew.json`: what each role may change there (`domains`), the files several tasks may touch (`shared`),
  the repositories it is built on (`uses`), what its kit holds, and its gates.
- `AGENTS.md`: its rules, in a page. `CLAUDE.md` and `GEMINI.md` import it where a vendor reads those.

What is the same everywhere is the team's: `tools/crew/team.json` (roles, review policy, how each vendor's
agent is started) and `tools/crew/roles/*.md` (a card a role). A repository may add its own notes to a
card in `docs/crew/roles/<role>.md`.

## 3. Repositories: an engine, and games built on it

The engine's repository holds the engine and the crew's tools. A game is a repository of its own:

- A task belongs to one repository. Work that spans two is two tasks joined by `deps`: the engine's task
  merges first, the game's task follows it.
- A role works where a repository gives it a domain. Engine programmers have none in a game; designers
  and gameplay programmers have none in the engine.
- A brief can pin files of another repository (`--reads engine:docs/crew/contracts/kit.md`); the agent is
  told when they change. A repository's decisions bind the repositories built on it.
- A game uses the engine through a kit, named in `engine.lock.json`. Moving to a newer engine is a task
  that changes that file and passes the game's gate with it. Nobody builds against a moving engine.
- An agent has one worktree a repository, made when its first task there starts. A session works in one
  repository: `crew next` takes new work only where the session stands, and says so when work waits
  elsewhere. The launcher starts each session where the agent's next work is.

## 4. Roles

| Role | Works on | Builds |
| --- | --- | --- |
| director | plans, briefs, decisions; answers questions; relays a person's verdicts | nothing |
| engine | the engine's kernel | from source |
| tools | harnesses, pipeline, build, the crew's tools | from source |
| gameplay | a game's code on the engine's interfaces | the game, on a kit |
| design | rules, systems, levels and tuning, as data | nothing: uses kits |
| art-model, art-surface, art-animation, art-environment, art-lighting, audio | content in batches, by rulebooks | nothing: uses kits |
| qa | tests, reproductions, soak and performance runs | from source |
| review | judges deliveries; changes nothing | nothing |
| integrator | merges, keeps integration green, publishes kits | integration builds |

An agent is a name, a role and a vendor (`crew agent add eng-codex-1 --role engine --vendor codex`). Several
agents may share a role; an agent has one role. People are not on the roster: a person acts as the
director from any terminal.

## 5. A task, from plan to merge

```
draft -> ready -> doing -> delivered -> approved -> merged
                    ^          |
                    +- changes-+      blocked (waits for an answer)      cancelled
```

1. **Plan.** The director writes tasks (`crew task new`, or `crew plan apply FILE` for a graph of them). A
   task names its repository and role, the paths it may change, what it depends on, the files to read
   first, and acceptance criteria. A criterion is one of three kinds: a fact a reviewer checks, `auto: COMMAND
   :: what it proves` which the gate runs, or `human: what a person judges` for taste. `--risk` says what
   the change can break, and with it how much care it gets; `--difficulty` how hard it is, and with it which
   model works on it (below, "Which model works on it"). A task that will be dear is told so when it is
   written: more than six criteria, or a brief beyond 6 kB.
2. **Claim.** `crew next` gives an agent the first ready task of its role whose dependencies are merged
   and whose paths meet no running task's. It puts the agent's worktree on a fresh branch `task/<ID>` from
   the integration branch and prints the brief: role card, task, what changed since, the commands.
3. **Work.** The agent changes only the task's paths (and, sparingly, the repository's shared files). A
   needed change elsewhere is declared (`crew excursion PATH --why`, taken back with `--withdraw`), a
   missing decision asked for (`crew ask`, `crew block`). `crew gate` runs the checks at any time. The
   director may change how a running task is judged (`task edit ID --strict ...`) and its priority at any
   time, and what it asks for (`--accept`, `--brief-file`, `--risk`) between two sessions of its agent: a
   brief that asks for too much is written anew, not amended until nobody can follow it. Work that takes
   several sessions follows the integration branch: before each session the launcher brings the task's
   branch up to date (a fast-forward, or a merge without conflicts that touches no file in work), so that
   what merged since, a mended tool or a contract, is there. A branch that cannot follow stays as it is
   (`task.catchup` in the events says why), and the merge of its delivery decides.
4. **Deliver.** `crew deliver --report FILE` commits, runs the gate and, if it passes, hands the task to
   review. The report answers every criterion (`A1: met - evidence`). Inside a session the launcher started
   the command runs only the checks that take seconds and hands the work in; the session ends, and the
   launcher commits the tree as it then is, runs the gate and delivers, or leaves the task with its author
   and mails the step that failed with its log. No session waits for a build or a test run: at every look
   at one an agent reads its whole context again (the first live task's session spent 56 minutes and 7.5
   million input tokens waiting for two gate runs of a change of 21 lines). `--now` runs the whole gate
   inside the session. A report proves each criterion once, by the cheapest thing that does.
5. **Review.** A reviewer that had no part in the work gets the diff, the brief, the report and the gate's
   record, with its worktree at the delivered commit and the program that gate built. It approves, or returns
   the delivery with numbered findings (below). The author answers each, in code or in the report alone.
6. **Merge.** `crew merge` merges approved tasks into the integration branch one at a time, runs that
   repository's integration gate on the merged tree, and commits or backs out. What fails or conflicts goes
   back to its author with the reason. The notes of the task's reviews go to the director, who makes a task
   of one that matters.

A person moves `main`: the crew integrates on `crew/main` and never pushes.

### What a review judges

**What it finds has a weight.** A finding (`F1`) returns the delivery: a criterion that is not met, a wrong
result, a crash, a leak or a race for input that really occurs, a cost beyond what the brief allows, a
contract broken without its document, a new behaviour whose break nothing would show. A note (`N1`) returns
nothing: a case no real data meets, a cost within the noise, wording, one more test of what is covered, an
old fault the change does not touch. A verdict of `changes` with notes alone is refused, and so is an
approval with a finding.

**The whole change is read once** by as many reviewers as its risk asks for, one, or two for high risk, or
as the director says for the task (`--readers`). Two read side by side; the author begins when both have
finished, and hears both at once. A reading stands when the author mends something. **What comes after
judges the answers**: the reviewer who raised a finding, where it is free, gets the findings, the author's
answers and the diff since, answers each (`R2.F1: settled - what was checked` or `open - what is still
wrong`), and looks at what the mend itself may have broken. Where a second reader is still missing, that
reader judges the answers too, in the same session. A task is approved when enough reviewers have read it,
no finding is open and one of them has approved the delivery as it is. (Every re-review used to be a whole
one, and a mend of ten lines voided both approvals: a task of 2026-12-21 had nine reviews, the last five for
a missing test and for costs of 9 to 13 µs.)

**In the dimensions the crew cares about.** `review.dimensions` in `team.json` names them: logic, tests,
performance, picture, memory, stability (can it crash the CPU or lose the GPU device) and contract. The
reviewer's brief puts each as a question and shows what the gate's probes measured (section 6). A review of a
whole change carries one line a dimension: `Performance: ok - what was checked and found`, `Picture: finding
F2`, `Tests: note N1`, or `Memory: n/a - why it does not apply`. A low-risk change and a review of answers
carry a line only for the dimensions the probes flagged, which cannot be `n/a`.

**The director may take a delivery as it stands** (`crew settle ID --note WHY`), once it has been reviewed:
what is open is accepted, in the brief, so that nobody raises it again, and the task goes on to its merge.
That is for a finding that is true and costs more to mend than it is worth.

### The loop

`crew run` does by itself what stands between the steps above, until nothing moves without a person:

```
write -> build and test -> measure -> review in every dimension -> findings: write again
                                                                 -> approved: merge, gated again
```

Each round it merges what is approved, starts a session for every agent of the run that has work
(reviewers first, `loop.parallel` or `--parallel` at a time, no task with two agents but two reviewers where it
asks for two), and waits for one to end. A gate that fails after a session and a review with findings both bring the
author back with what failed: the step and its log, the measured values, the numbered findings. A gate that
could not run is nobody's fault (no GPU within its wait, no build slot, a folder a program holds): the
delivery stays handed in, the task waits for the director, and `crew unblock` gates it again before any
session is spent; a merge in that state stays approved and is tried again. The run ends when every task in
it is merged, parked, blocked, waits for a person's verdict or belongs to agents that take no part, and says
for each which it is.

Sessions are what the work costs, so the loop is bounded on every side:

- A task has `loop.maxSessions` (4) sessions of its author and `loop.taskTokens` (10, 30 or 80 million by its
  risk, its reviews' included), and reviews may return it `review.rounds` (2) times. Beyond any of these it is
  parked: blocked, with the reason, and the director is told. `crew settle` takes what there is, `task edit`
  mends what it asks for, `crew unblock ID --note ...` lets it go on and counts from there. A task that does
  not pass after that needs a look at the task or its brief, not one more try.
- An agent that twice ends a session on a task without a delivery or a verdict is not started on it again
  in that run. A failed gate counts as a session's result only if it ran on what that session handed in.
- A run starts at most `loop.sessions` (12) sessions, lasts `loop.hours` (8) and starts none after
  `loop.tokens` (100 million); `--sessions`, `--hours` and `--tokens` change that, `--task ID...` keeps the
  run to a part of the board, `--only` and `--also` choose its agents, and `--dry-run` says what it would
  start with and what would stand still. A run with `--task` brings everyone whose role its tasks need.
- A vendor's account that has nothing left for the crew starts no session. The run waits for it where it
  begins anew within the run's hours, and ends where it does not.
- A session lasts `launch.timeoutMinutes` (120) at most, and knows it: its brief names the time, and every
  command reminds of it when less than 25 minutes are left. One that is stopped all the same leaves its work
  uncommitted in its worktree, and the next session's brief begins with that.
- `crew stop` ends it after the sessions that are running, also where it would have gone on as a new
  process.

What each session spent (seconds, tokens in and how many of them came from the cache, tokens out, the cost
a vendor reports) is added to its task and to the run's summary, also where the session was stopped and told
nothing itself. `crew costs` shows what each task has taken, its reviews' part and how often it was returned,
the dearest first.

A merge that changes the crew's own code waits until no session runs, and the run then goes on as a new
process: sessions and their launcher never run two versions of the tools. A session or a merge that fails in
a way nobody foresaw is told in the run's lines and ends as its own result: the other sessions go on. `human`
criteria stay what they are: the loop stops there and says so.

### Which model works on it

The strongest model takes several times what a light one does, and a plain change comes out the same. So a
session runs on what its task needs, and on the account that has room. `models` in `team.json` holds the
rules, `crew limits` shows the accounts and what a task would get now, and a run names the model of every
session it starts.

| Difficulty | For | Claude | Codex | Effort |
| --- | --- | --- | --- | --- |
| `easy` | a change whose place and shape are known: documents, data, a small tool, a renaming | haiku | gpt-6.1-terra | high |
| `medium` | contained work that takes thought: a pass, a tool, a bug whose cause is known | sonnet | gpt-6.2-sol | high |
| `hard` | an algorithm on a frame's path, a change across systems, a bug nobody understands | opus | gpt-6.3-astra | very high |

- Where nobody said how hard a task is, its risk does: low is easy, normal medium, high hard.
- What one session of a light model did not bring through (a failed gate, findings, nothing handed in) goes to a
  middle one, what two of a middle one did not to a strong one. Cheap first, and never cheap for long.
- Reviews and tasks of high risk get a middle model at least, a review of answers medium effort.
- A new task goes to Claude while that account has room, one that reads much and is not hard (`--bulk`) to
  Codex. An account runs low when its week is used up faster than it passes: with 60% of the week to go, room
  means at least 45% left (three quarters of it). Then the other vendor goes first, and where both run low, the
  one with more left for its time. The last tenth of any window is the person's own. An account nobody can read
  counts as having room. Where one model alone has used up a window of its own, the next stronger one takes its
  work.
- A review goes where there is room too, and there to another vendor than its author's first: another model sees other
  mistakes. What makes it independent is not the vendor: it is another agent's, in a new session, which is not given
  the memory that the vendor's program keeps of the project's earlier sessions (`judging`, section 10).
- The director's word holds against all of it: `--vendors` (whose agents may take it up), `--effort`, a model
  kept for one agent (`crew agent edit NAME --model M`).

### What a task costs

A session's price is its context, read again at every step: of the crew's large sessions in December 2026,
44% of the price was rereading, 38% what they wrote, 19% what was new to them, at 60 to 465 steps with 150
to 220 thousand tokens each. So a task gets cheaper by fewer steps, a smaller context, less thought where
little can go wrong, and above all by not going round again. The crew does its part by itself:

- **Model and thought follow the task** (above). `crew costs` names the models each task ran on.
- **The context is bounded.** Sessions summarize it at 150,000 tokens (recorded sessions, replayed with that
  bound, would have read about half), and Claude's load only the tools a session uses, without the person's
  own servers: 15 to 20 thousand tokens less at every step.
- **Nothing is shown twice.** A reviewer takes the gate's results as they are and runs the program that gate
  built; a merge that adds nothing to the delivered tree does not test it again; a change of one tool runs
  that tool's tests.
- **A failure that is not the change's costs its author nothing** (section 6).

The rest is the director's, and it is the larger part:

- **Not everything is a task.** The board, the brief, the gate and the review have a price that work of one
  session does not earn back: a small task of December 2026 took 23 minutes beyond its own work, and three
  sessions read the same code for it. A person's own session does it instead, and `crew read` lends it other
  eyes (below); large work it leads itself, with helpers of its own (below too). The board gets what goes on for
  many hours with nobody watching, or on another vendor's account.
- **Ask for what will be used.** Each criterion is evidence someone makes and someone else checks. Three that
  matter beat eight. No table of cases, film or tool of its own where a probe's value or a test shows it.
- **Say the risk as it is.** `low` for documents, data, and tools nothing depends on; `high` for what can lose
  the device, corrupt a scene, move a frame's cost or break a contract. High risk brings a second reader of the
  whole change and the deepest thought of everyone, so it is dear.
- **Decide once.** At the third decision on one task the brief is at fault: write it anew.

### One reading, without a task

`crew read` is for a change that a session made outside the board. It gives the change as text (what is not
committed yet, `--commit SHA`, or all since the branch left `--base BRANCH`; paths narrow it) to one short session that
had no part in it. The session is new, knows the repository's rules and not what earlier sessions noted, and `--about`
is all it hears from the author: what the change is for, without which nobody can say that it does something else. That
makes the reading independent, whichever vendor's model it is. The account with room pays, another vendor's than the
caller's first where both have it; `--vendor` names one.

The reader may look at the code around the change; it writes nothing and builds nothing, and answers with at most eight
findings, a line each. A middle model reads, with `--difficulty hard` a strong one. It takes some minutes: start it
beside the tests. The caller checks each finding: what is right is mended, and what the caller turns down goes to the
person with the reason, for the author of a thing does not have the last word on it. A second reading pays only where
the mending changed much. The office notes what a reading took (`crew events`), and nothing else.

A new helper of the session's own program is second best: it does not know the conversation, but its program hands it
the project's memory, which the author's sessions wrote. A fork of the session is no reader, for it knows all its author
thought, nor is a helper that worked on the change.

### A session with helpers of its own

Large work is led by the person's own session, with the helpers its program brings (subagents), and without board,
briefs or deliveries. The session has the whole in view, may cut it anew at any time, and answers for the result.
The crew lends it tools:

- **A worktree each.** The session's branch starts at `main` and has a worktree outside the person's checkout; every
  helper that writes code gets one of its own from that branch (`git worktree add DIR -b NAME BRANCH`). `air.py build`
  and `air.py test` work there as anywhere: a new tree takes the libraries and the compiled shaders of the person's
  checkout. The first build of `aircli` and `air_tests` takes a minute and 4 GB, the later ones seconds. Scenes made of
  files are found with `AIR_SCENE_ASSETS` set to the checkout's `.deps/scenes`. What was made for the work goes when it
  has landed.
- **Pieces that do not meet.** Each helper hears which files are its own. What the pieces share (a public header, an
  interface) the session settles first, so that they can start from it side by side.
- **A helper's task fits a page:** the goal, its worktree by its full path (its shell may start in the person's
  checkout at every command), its files, what must not change, how the result is shown. It returns a commit that
  builds, with its test. The session reads it and merges it into its branch before anything builds on it.
- **One GPU.** Every render and every timing goes through `crew gpu -- COMMAND`, one call for each: a script of many
  keeps the card from all the others (section 8).
- **Before it lands, the whole is judged** in the session's worktree. `air.py check` comes first. `crew probe` compares
  frame time, memory and picture with the integration branch, which has to stand on `main` for that (`git merge
  --ff-only main` in its worktree); `--all` for high risk: the GPU's own validation too. A time that moved counts when
  it moves again: the same program differed by 13% on a busy machine. `crew read --base main --difficulty hard` has the
  change read, by a session that had no part in it; high risk is read by two, side by side, so that neither knows what
  the other found (`--vendor claude`, `--vendor codex` where both have room). The work goes onto `main` when the person
  says so.

## 6. Gates

Every delivery passes the gate of its repository; the rules are data in `crew.json`.

- **Static, seconds:** ownership (every changed file inside the task's paths, a shared file or a declared
  excursion), hygiene (UTF-8, LF, no stray binaries, size, JSON and Python that parse), forbidden terms on
  added lines, formatting, and the repository's own quick checks (`checks`: a command each, run when files
  it cares about changed; `{filelist}` hands it those files).
- **clang-tidy in the static gate:** changed `.cpp` files under `src`, `apps` and `tests` use the worktree's
  `build/compile_commands.json`, or the selected configuration's includes and definitions in its CMake
  `.vcxproj` files. Up to four run together, small files first, within one shared budget of two minutes. Only
  errors on added lines in those sources or changed headers they include stop the gate. Older errors are
  counted in one line; the logs keep their diagnostics. Files that time out or lack compile settings are named
  as not checked and hold nobody. A missing clang-tidy (PATH or Visual Studio's bundled LLVM) or build tree
  skips the check explicitly. Header-only changes launch no analysis.
- **Affected, minutes:** `affected` maps changed files to what must be built and run. Documents and data
  build nothing; a tool's change runs that tool's tests (`python`: folders of tests, patterns of test files,
  or `{file}`, the changed test itself), each test in a process of its own and eight at a time, so two tests
  share no file; engine source builds and runs the engine's tests.
- **Probes:** after the tests, what the change costs and shows against the integration branch (below).
- **Acceptance:** the task's `auto:` commands, with `{py} {root} {out} {tmp} {kit} {tools:NAME} {exe:NAME}`
  and applications by name (`{aircli}`), run without a shell; `gpu` ones under the GPU lock.
- **Integration, on the merged tree:** the build, tests and smoke runs `integration` names, only when the
  merge changed something that builds, and the probes its files call for. Where the merged tree is the
  delivered one (nothing else has merged since), the tests its gate passed are not run again.

A gate's record (steps, times, the tree's fingerprint, which tools ran) is kept with the task. A tree that
changes after its gate is not what was reviewed: the delivery is refused and returns to its author.

**A test that fails is asked again before it stops anyone.** It runs once more by itself: what passes then
failed for what ran beside it (a time limit under load, a file two tests wrote). A Python test that fails
alone too is run on the integration branch: what fails there as well is not this change's, and the director
is told once a commit. Neither stops the delivery; the record says both, and the reviewer judges whether the
change can have a part in it. (All three gates that failed one task of 2026-12-21 failed for tests it had no
part in, and each cost a session.) A test program that crashes runs whole once more, since nothing after the
crash was tested: that run counts, the reviewer is told of the first, and a second crash stops the delivery.

What a gate runs keeps its temporary files in its agent's folder (`tmp/<agent>`). Test programs use fixed
names there: a merge's run and a delivery's, side by side in one folder, delete each other's files.

A repository that comes to the crew with failing tests names them in `gates.knownFailures`. A test run that
fails those alone passes, and its record says which; a failure that is not on the list, or a run that does
not end in its summary, is judged as anywhere else. Each name on the list has a task that mends it, and the
delivery that mends a test takes it off the list.

A test program that writes nothing for `gates.testQuietMinutes` (15) is stopped with what it started, and
the step names the test it stood at: a hang costs a session a quarter of an hour, not the hour and a half a
run may take. `crew deliver` does not repeat a gate that has just passed on the same tree (`crew gate`, then
`crew deliver`, is one build and one test run).

### Probes: what a change costs and shows

A test says whether code does what it should. A probe runs the program and measures it: frame and pass
times, video and process memory, whether the run ended clean, and whether the picture is still the one the
integration branch renders. A repository names its probes in `crew.json` (`gates.probes`): the command,
the changed files that call for it (`when`), what makes a run sound, and the values to read from its report
(a path of keys, `*` for every element, `name[key=value]` for the elements with that field).

```
{"name": "cornell", "when": ["src/renderer/**", "src/features/**"], "needs": ["aircli"], "gpu": true,
 "repeat": 2,
 "run": ["{aircli}", "render", "--backend", "d3d12", "--scene", "cornell_box", "--profile",
         "--report", "{probe}/report.json", "--output", "{probe}/frame.pfm"],
 "report": "{probe}/report.json", "crashes": "out/crashes",
 "sound": [{"path": "passed", "is": true}, {"path": "errors", "empty": true},
           {"path": "frames.*.validationErrors", "empty": true},
           {"path": "memoryAfterShutdown.*.usedBytes", "empty": true}],
 "measure": [{"name": "gpu frame", "dimension": "performance", "path": "frames.*.gpu.frameMs", "last": 32,
              "reduce": "median", "unit": "ms", "worse": "higher", "warn": 0.06, "fail": 0.3, "noise": 0.2},
             {"name": "video memory", "dimension": "memory", "path": "frames.*.videoMemory.usageBytes",
              "reduce": "max", "unit": "MiB", "scale": 9.5367431640625e-07, "warn": 0.03}],
 "images": [{"name": "frame", "file": "{probe}/frame.pfm",
             "compare": ["{aircli}", "compare", "{baseline}", "{file}"], "value": "rmse", "warn": 1e-07}]}
```

- **Sound.** A run counts only if it exits with 0, leaves no new file in `crashes` (a minidump of the CPU,
  a crash dump of the GPU), writes its report, and the report passes the `sound` rules: no error, no
  validation message, no memory left at shutdown. A run that is not sound fails the gate, and its values
  are not read.
- **Compared.** Every value is compared with the same probe on the integration branch: the baseline,
  measured from the integration worktree's own build. Both sides are measured by the same machine minutes
  apart, because a frame's time moves with what else runs: a task's gate measures the branch as well as the
  change, and a merge measures the branch before it touches the tree. What was measured is kept by commit
  in `office/baselines` and serves where the branch cannot be measured: inside a session (`crew probe`),
  while a merge holds its worktree (a verdict against the change then waits for it), or once the branch
  has moved on in what the probe watches. Of `repeat` runs the best value counts. A value is `same` within
  `noise` (absolute) or `warn` (relative), `worse` or `better` beyond `warn`, and fails the gate beyond
  `fail` or outside `max` / `min`. A time fails a gate only against a baseline measured in that gate:
  against a kept one it is flagged, and the next gate that measures both sides decides.
  `"reduce": "growth"` reads what the frames that count gain from their first to their last: a leak. An
  image is compared by the repository's own tool; one that differs comes with a sheet, a PNG of the
  baseline's frame, this one and their difference times 8, kept with the task for the reviewer to open.
- **Not held against the wrong one.** Where the integration branch does not pass a probe itself (a lost
  device because another process holds the memory, a branch that was broken), the director is told once a
  commit, and no change and no merge is held to that probe until it does: the run's faults are shown, the
  gate passes, and the reviewer answers them under stability. Whether a run ends well is asked of the
  branch as it is now, also where the values are compared with an older commit's. The same holds value by
  value: one the branch does not report either (a pass that was renamed: `absent`), or one that is outside
  its `max` / `min` on the branch itself, is told to the director once a commit and held against no change.
- **Answered.** A flagged value does not fail the gate: the change may intend it. The review has to answer
  it in its dimension and cannot call that dimension not applicable (section 5). A task that must keep
  something as it is says so (`--strict picture`, `performance`, `memory`): a flag there fails its gate.

The probes run in the gate after the tests, so after the session and outside it, and again on the merged
tree. A session's own `crew gate` leaves them out; `crew probe` is the one look at them an author takes
before handing in. A probe with `"risk": "high"` runs for high-risk tasks only, and when named: the slow
checks, kept for the changes that can do most harm (the engine's `validation`: eight frames under the
GPU's own validation with full crash dumps, seconds to minutes by what the driver has cached).

Their limits come from the machine: measure a probe's spread from run to run before setting them, and set
`warn` at about three times that. The engine's three (the path tracer accumulating, the hybrid real-time
frame, the open sea) spread on the crew's machine by 2.5% in frame time at most, by nothing in memory and in
the accumulated pictures, and by an rmse of 0.001 in the real-time picture; the CPU's own work spreads by
30% while other sessions build, so only a doubling is flagged there. Their CPU memory grows by the same 0.9
to 3 MiB over the last 32 frames in every run (what a profiled run records), their video memory by nothing:
growth beyond that is a leak.

## 7. Staying consistent

- **Briefs pin what they depend on.** At claim, the versions of a task's `reads` and the list of decisions
  are recorded. Every later brief names what changed since; `crew ack` records that the agent read it.
- **Decisions and contracts are files.** `docs/crew/decisions/NNNN-title.md` holds what binds everyone,
  `docs/crew/contracts/` what one side promises another. They change through tasks, so they are reviewed.
- **Paths do not overlap.** Two running tasks never hold the same files, so merges are clean by
  construction; the few files many tasks must touch are listed as `shared` and take small additive edits.
- **Mail informs, briefs instruct.** `crew say` and `crew ask` are for questions and notices. Nothing said
  in mail changes a task: the director decides (`crew decide`, which adds to the brief) or edits the task
  (`task edit`, which replaces it; the decisions stay below the new text).
- **Leases end.** A task or a review that nobody touches goes stale and is shown on the board; `crew task
  release` returns it, and whoever continues finds the branch as it was left. `crew task release ID --vendors
  V` hands a task its author could not finish to an agent of another vendor: it continues the branch, answers
  the last review's findings and has as many sessions as a new task.
- **Nobody fixes what is not theirs, and nothing found is lost.** Whoever meets a bug or missing work outside its task,
  an agent or a person's own session, files it (`crew propose`): a draft with a reproduction and a criterion. The
  pictures, logs or the script that show it go with it (`--evidence`) and lie with the task as long as it does, while
  worktrees go and output folders are cleared. The answer names open tasks that may be the same. The board's page
  (`office/board.html`, written anew by every command that files or decides a task) shows drafts first, with their text
  and pictures: a person or the director decides by it. `crew task ready ID` gives a draft to the role that owns the
  code, `crew task cancel ID` drops it, and what a person's session did itself is closed with `crew task done ID --commit
  SHA`, once the integration branch has the commit.

## 8. Builds that do not slow agents down

- **Most roles never compile.** The integrator publishes a kit from the integration build (`crew kit
  publish`, which builds the integration head first, so that a kit carries what its commit builds):
  executables with their runtime, compiled shaders, the tools that go with them. Design, art and review
  agents run that. Nothing relinks an executable under a running agent.
- **A game compiles nothing.** Its rules are scripts that the pinned kit's programs check, test and run
  (`docs/playbooks/scripting.md`), so its gate takes seconds. One that has C++ of its own builds against the
  pinned engine: `crew configure` passes the kit's SDK to its CMake; for a kit without one, the engine's
  source at the kit's commit, which the game's build tree then builds once (`docs/crew/contracts/kit.md`).
- **Reviewers run what the gate built.** The program and the shaders a delivery's gate built are kept in
  `deliveries/<ID>` until the next delivery or the end of the task, and the reviewer's brief names them. (Nine
  reviews of one task had each built the engine again, up to eighteen minutes.) Its test program is not kept:
  tests read the tree they were built in, and the gate has run them.
- **Builds take turns.** `crew build` runs in one of the machine's build slots with a share of its cores,
  writes the whole log to a file and prints only the errors, each once, as `file:line: message`.
- **The crew's work gets every core at full speed.** The system holds back what it takes for background work: half the
  speed, and the efficient cores alone where a processor has such. With several sessions at work those are full while
  the fast ones idle (on the crew's machine a test of 12 seconds took 94, and one start of git up to two minutes). So
  whatever a crew command, a build or a test run starts is told to run at full speed on all cores. Compilers and the
  engine's tests do so below the priority of a person's own programs, which never wait for them; what starts them
  does not (docs/architecture.md §10). What runs under the GPU lock is timed: the same, at the normal priority.
  `crew machine --cores all` leaves everything but that to the system.
- **Gates build little.** Only what the changed files affect; a merge of documents or data builds nothing.
- **No session waits for a build it could find done.** Before a session starts, the launcher builds what
  the task's paths call for (the `affected` rules' targets), outside the session: a new worktree's first
  build takes a quarter of an hour, and the agent's own builds then compile only what it changes
  (`launch.warmUp` in team.json; the brief says what was built). After the session the launcher runs the
  delivery's gate the same way.
- **What build trees share is read-only.** Third-party sources, the pinned engine source and kits serve
  every worktree: a configure or build that writes there makes every other tree build again and fails
  inside a sandbox. Such a write is a defect to file, not something to allow.
- **Sandboxes are slower builders.** Where a sandbox keeps build nodes from reaching each other, `crew
  build` notices the first failure, builds that tree on one node from then on and lets the compiler use the
  slot's cores. `crew machine` shows and changes the slots, the generator and each repository's arguments.
- **One GPU.** Everything that renders or is timed runs as `crew gpu -- COMMAND`, which waits for its turn. Who came
  first goes first, but a minute at the card in the last half hour counts like coming a minute later, for a
  session in all its checkouts together: a picture does not wait for a series of films. So a script takes the
  card for each of its renders, not once around all; one that is started under the lock itself may ask again.
  `crew gpu --show` says who has the card and who waits, by their checkouts (`--as NAME` for another name). A
  command ends with the `crew gpu` that started it, also where that is killed.
- A sandboxed session is given the lock's folder (`--add-dir {gpulock}` in the vendor's template), wherever the machine
  keeps it, and the team's shared caches (`--add-dir {cache}`, the team folder's `cache`): a fresh worktree's
  first configure takes the shared shader store's publish lock there.

### What the work leaves behind

Scratch, logs, old kits and idle build trees fill a disk within weeks, and an agent that finds it full
stops. So each kind of leftover has a rule that says when nobody can need it any more, and `crew dispatch`,
`crew launch` and `crew merge` apply the rules once a day by themselves (`housekeeping` in `team.json`
holds the numbers; 0 switches a rule off):

| What | Goes when |
| --- | --- |
| `tmp/<agent>/` scratch of sessions and builds | a day after it was last written, while no session of the agent runs and no open task's brief names it |
| `out/<agent>/` logs, reports, captures | a file is two weeks old, the agent holds no task or review, and no open task's brief names it or its folder |
| `office/log/<agent>/` session logs | after a month |
| `kits/<repository>/` | all but the newest five; never one a lock file names or a build tree is configured against |
| `src/<repository>/<commit>/` | no kit, no build tree and no integration head stands on that commit |
| `deliveries/<ID>/` | its task is merged or cancelled |
| `wt/<agent>/<repository>/` with its build tree | its agent is retired or has not worked for a month, and nothing uncommitted is in it |
| branches `task/<ID>` | the task is merged and no worktree is on the branch |

`crew clean --dry-run` lists what would go and why, `crew clean` removes it now, and `crew clean --usage`
shows what each part of the team folder holds. Nothing else is touched: no file of a repository, no build
tree of an agent at work (it is a cache: a build that starts from nothing costs an hour), nothing outside
the team folder, nothing in it that the crew did not make. A link or a junction is removed as a link and
never followed: what it points to (a shared third-party folder) belongs to someone else. A worktree that
holds uncommitted files, or commits that are on no branch, stays until a person has looked at it. So does
everything of a repository that is gone from where it was registered: its worktrees may be the last copy of
its files. The board says so, and its tasks wait. `crew repo retire NAME` takes one off the board that does not
come back, once no task of it is open; what its tasks recorded stays readable.

## 9. Content in batches

Models, textures, materials, animation, environments and sound are made by rules: a rulebook a kind, specs
that list what to make, builders that make it, validators that check it, a manifest that proves it
(`docs/content-harness.md`). Lighting has its own harness (`docs/lighting-harness.md`). A batch is one
task: the agent delivers the spec, the builder and the manifest; the gate checks the manifest against the
spec; the reviewer makes a sample again. What cannot be measured (does it look right?) is a `human:`
criterion with a review sheet for the person.

## 10. Vendors

A vendor is a template in `team.json`: the command line, how the prompt goes in, what its sandbox modes
are called, how its result is read. `crew launch AGENT` starts one session with one prompt: "run `crew
next` and do what it says". `crew dispatch` starts every agent marked `auto` that has work, a few at a time,
once; `crew run` goes on, round after round, until nothing moves without a person (section 5).
An agent may carry a model and arguments of its own (`crew agent add ... --model M --option=-c
--option=key=value`, `crew agent edit`); they hold against what its task would get (section 5): keep them for
a trial.

- The template says how a vendor is told its effort (`effort`), bounds the context (`--autocompact`,
  `model_auto_compact_token_limit`) and names the tools it loads. The output is an event stream, so that a
  session that was stopped can still be counted: from its messages, or from the vendor's own record of it.
- `read` is the vendor's command line for one reading (`crew read`, section 5): it takes the prompt as its input and may
  write nothing.
- `judging` is what the environment of a session that reviews adds: it turns off the memory of earlier sessions that
  the vendor's program would hand to every new one, for the author's sessions wrote it too.
- Some sandboxes keep `.git` read-only. So the launcher does, before the session and outside the sandbox,
  what needs git: it claims the task, puts the worktree on its branch (or at the delivery under review)
  and checks out the sources the work builds against. The session's own `crew next` finds all of it in
  place and only prints the brief.
- An agent whose sandbox cannot commit delivers a snapshot; the launcher (or `crew snapshot`) commits it
  after the session, and refuses a tree that changed after its gate.
- A reviewer that leaves without a verdict gives the review back at once.
- Tools and tests must run inside the tightest sandbox of the crew, or its agents cannot check their own
  work. Three things have failed there, each found by an agent's first real session:
  - a folder made by Python's `tempfile.mkdtemp` or `TemporaryDirectory` is made for its owner alone, and
    a session under a restricted token cannot enter it, though it made it. Every Python a session starts
    therefore loads the crew's site hook (`tools/crew/sandbox`, put on `PYTHONPATH` by the launcher), which
    gives such folders their parent's permissions. An isolated Python (`-I`, as the build starts its
    tools) does not load it: code that runs there makes its scratch folders with a plain `mkdir`
    (`tools/shader_cache.py`, `crew.store.new_folder`, `content.harness.new_folder`);
  - a configure or build that writes into a folder shared between worktrees (section 8);
  - a build on several nodes, which `crew build` falls back from by itself (section 8).
- Files that agents hand over (reports, reviews, plans) may start with a byte order mark, which some
  shells write: the office reads them without it. In the repository the hygiene check refuses one.
- Where a vendor has hooks, an edit outside the task's paths is refused before it is made (`crew guard`).
  The gate refuses it afterwards in any case.
- Every session's log, cost and result are recorded in the office (`crew status`, `crew events`).
- `crew doctor` says what this machine has of what the crew uses. A vendor's newest models want its
  newest command line: an old one is refused them, and the run says so (`no delivery: The '...' model is not
  supported ...`). Update the program then, or name another model in `team.json`.

## 11. Commands

```
crew init --root DIR                      make the office with this repository as its first
crew install                              put the tools of the integration head into the office
crew repo add NAME --path DIR | new NAME --path DIR | retire NAME | list
crew agent add NAME --role R --vendor V [--model M] [--option ARG]...   | agent edit | agent retire | agents
crew task new --repo R --role R --title T --paths P... --accept A... [--deps] [--reads] [--risk high]
              [--strict picture|performance|memory]        what the change has to keep as it is
              [--difficulty easy|medium|hard] [--bulk]     which model it needs, and that it reads much
              [--effort medium|high|xhigh|...]             how hard it is thought about (default: by difficulty)
              [--vendors V...]                             whose agents may take it up
              [--evidence FILE...]                         pictures, logs, a script: kept with the task
crew task edit ID [--accept A...] [--brief-file F] [--risk R] [--effort E] [--strict ...] [--priority P] [--evidence FILE...]
crew task ready | draft | cancel ID       the director: let a draft start, hold it back, drop it
crew task done ID --commit SHA            a person's session did it, and the integration branch has it
crew task release ID [--vendors V...]     take a task back; with vendors, hand it to another make of agent
crew plan apply FILE                      a graph of tasks from one JSON document
crew status | board | events | doctor     the board in text, as a page, the log, the machine
crew costs [--all]                        what each task has taken: sessions, returns, tokens, models, its reviews' part
crew limits [--fresh]                     what is left on the vendors' accounts, and which model a task would get
crew read [PATH...] --about TEXT [--commit SHA | --base BRANCH] [--vendor V]   a new session reads a change once
crew machine [--build-slots N] [--cores fast|all] [--repo R --add-cmake-arg=-DNAME=VALUE]     this machine's settings

crew next | brief | ack | heartbeat       an agent: take work, read the brief again, acknowledge changes
crew gate [--static] | deliver --report F [--now] | excursion PATH --why W | block --need N
crew probe [NAME...] [--all] [--list]     measure your tree against the integration branch (section 6)
crew ask TEXT | say --to AGENT TEXT | inbox                mail: questions to the director, notices, reading it
crew propose --kind bug --role R --title T --paths P --accept A --brief-file F [--evidence FILE...]     file a bug or a
                                          follow-up: a draft
crew review ID --verdict approve|changes --file F          a reviewer
crew verdict ID A2 --accept|--reject      a person's judgement of a `human` criterion
crew unblock ID --note ANSWER             the director: the answer a blocked task waits for
crew decide ID TEXT                       the director: answer a question in the task's brief
crew settle ID --note WHY                 the director: take a reviewed delivery as it stands
crew merge [ID...] | snapshot ID          the integrator
crew build --target T | configure | kit publish|list|path|pin|prune
crew gpu [--as NAME] -- COMMAND | gpu --show               what renders or is timed, one after another; who waits
crew clean [--dry-run] [--kind K...] [--usage]             remove what the work left behind (section 8)
crew launch AGENT [--dry-run] | dispatch  start sessions: one, or one round of them
crew run [--task ID...] [--only A...] [--also A...] [--sessions N] [--hours H] [--tokens M] [--dry-run] | stop
                                          the loop: merges, sessions and reviews until nothing moves
crew items add|next|done|status ID        a batch task's queue of small units
```

Every command prints a few lines, refuses with `crew: reason` and exit code 1, and takes `--agent NAME`
where the caller is not in its own worktree.

## 12. Starting and adopting

1. In the engine's checkout: `python tools/air.py crew init --root <team folder>` (add `--cmake-arg` for a
   shared third-party folder and `--gpu-lock-dir` to share an existing GPU lock). It creates `crew/main` at
   the current commit and installs the tools into the office.
2. `crew repo new GAME --path DIR` makes the game's repository from the template, or `crew repo add` brings
   an existing one in. A new one starts with a placeholder game, all in scripts, that plays and is tested headless:
   `python tools/project.py check` there is the loop of every role (`docs/roles.md`).
3. `crew agent add ...` for each agent; `crew doctor` checks the vendors' command lines.
4. `crew plan apply docs/crew/backlog.json` seeds the first tasks, or write your own.
5. `crew launch AGENT` runs one session, `crew dispatch` one round of them, and `crew run` keeps the board
   moving until nothing moves without you. `crew status` and the HTML board show where things are; `crew
   verdict` records what you judge.
6. When `crew/main` holds what you want on `main`, merge it yourself.
