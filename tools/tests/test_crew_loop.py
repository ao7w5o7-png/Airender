"""The loop: `crew run` keeps the board moving until nothing moves without a person."""

from __future__ import annotations

import json
import threading
import time
from unittest import mock

from crewtest import CrewCase, git
from test_crew_probes import BASE, COMPARE, RENDER, RULES

from crew import board, dashboard, loop, mail, store  # noqa: E402
from crew import office as office_module  # noqa: E402

SCRIPT = "Do as the script says.\n\n```mock\n{script}\n```\n"


def scripted(**script) -> str:
    return SCRIPT.format(script=json.dumps(script))


class Runs(CrewCase):
    """Whole runs, the sessions played by the scripted agent."""

    def run_loop(self, *arguments: str) -> str:
        return self.ok("run", "--only", "des", "rev2", *arguments)

    def state(self) -> dict:
        return json.loads(loop.state_file(self.office).read_text(encoding="utf-8"))

    def test_a_task_goes_from_ready_to_merged_by_itself(self) -> None:
        task = self.new_task(brief=scripted(write={"docs/design/note.md": "# Note\n\nWhat it is for.\n"}))
        text = self.run_loop()
        done = self.task(task)
        self.assertEqual(done["status"], "merged", text)
        self.assertEqual(git("show", "crew/main:docs/design/note.md", cwd=self.repo), "# Note\n\nWhat it is for.")
        self.assertIn("des: claim DES-1", text)
        self.assertIn("des: DES-1 delivered", text)
        self.assertIn("rev2: DES-1 review 1: approve", text)
        self.assertIn("DES-1: merged as", text)
        self.assertIn("nothing more moves without a person", text)
        self.assertIn(f"merged: DES-1 as {done['merged'][:10]}", text)
        self.assertEqual((done["sessions"], done["reviewSessions"]), (1, 1))
        self.assertGreater(done["cost"]["seconds"], 0)
        state = self.state()
        self.assertEqual([(s["agent"], s["action"], s["moved"]) for s in state["sessions"]],
                         [("des", "claim", True), ("rev2", "review", True)])
        self.assertEqual(state["running"], [])
        kinds = [event["kind"] for event in self.office.events()]
        self.assertLess(kinds.index("run.start"), kinds.index("task.merge"))
        self.assertLess(kinds.index("task.merge"), kinds.index("run.end"))
        self.assertIn("spent: 1 session(s) of its author, 1 of reviewers", self.ok("task", "show", task))
        self.assertIn("no run is going", self.ok("stop"))
        status = self.ok("status", "--all")
        self.assertIn("[2 sessions]", status)  # what a task has cost stands beside it on the board
        self.assertNotIn("run: going", status)
        self.assertIn("2 sessions", dashboard.board_html(self.office))
        # While a run holds the office, the board says so, with what it is doing.
        state = {**state, "ended": None, "running": [{"kind": "session", "agent": "des", "task": "DES-9",
                                                      "action": "claim", "since": state["began"]}]}
        loop.state_file(self.office).write_text(json.dumps(state), encoding="utf-8")
        self.assertIsNone(dashboard.run_line(self.office))  # a state file alone is what a run that died left
        held = store.FileLock(self.office.dir / "locks" / "run.lock")
        self.assertTrue(held.acquire(0))
        try:
            self.assertIn("2 session(s) done; now: des on DES-9", dashboard.run_line(self.office))
        finally:
            held.release()

    def test_findings_send_the_work_round_until_it_is_approved(self) -> None:
        task = self.new_task(brief=scripted(review=["changes", "approve"],
                                            rounds=[{"write": {"docs/design/note.md": "# Note\n"}},
                                                    {"write": {"docs/design/note.md": "# Note\n\nBetter.\n"}}]))
        text = self.run_loop()
        done = self.task(task)
        self.assertEqual(done["status"], "merged", text)
        self.assertEqual([review["verdict"] for review in done["reviews"]], ["changes", "approve"])
        self.assertEqual((done["sessions"], done["reviewSessions"]), (2, 2))
        self.assertIn("rev2: DES-1 review 1: changes", text)
        self.assertIn("des: answer DES-1", text)
        self.assertEqual(git("show", "crew/main:docs/design/note.md", cwd=self.repo), "# Note\n\nBetter.")

    def test_a_task_that_never_passes_is_parked_for_the_director(self) -> None:
        task = self.new_task(brief=scripted(review=["changes"], rounds=[
            {"write": {"docs/design/note.md": f"# Note\n\nTry {number}.\n"}} for number in (1, 2, 3)]))
        with mock.patch.object(board, "session_limit", return_value=2):
            text = self.run_loop()
            parked = self.task(task)
            self.assertEqual(parked["status"], "blocked", text)
            self.assertIn("2 sessions have worked on it and it is not approved", parked["note"])
            self.assertEqual((parked["sessions"], parked["reviewSessions"]), (2, 2))
            self.assertIn("parked for the director: DES-1", text)
            self.assertIn("DES-1 (engine, design): blocked:", text)
            self.assertIn("DES-1 is parked", self.ok("inbox", "--agent", "director"))
            self.assertIn("task.stuck", [event["kind"] for event in self.office.events()])
            # The director's answer is worth as many tries again.
            self.ok("unblock", task, "--note", "the reviewer's finding is wrong: go on")
            self.assertEqual(self.task(task)["looked"]["sessions"], 2)
            self.assertIsNone(board.stuck(self.office, self.task(task)))

    def test_a_parked_task_handed_to_another_vendor_goes_on_with_its_branch_and_findings(self) -> None:
        task = self.new_task(brief=scripted(review=["changes"], rounds=[
            {"write": {"docs/design/note.md": f"# Note\n\nTry {number}.\n"}} for number in (1, 2, 3)]))
        with mock.patch.object(board, "session_limit", return_value=2):
            self.run_loop()
            parked = self.task(task)
            self.assertEqual(parked["status"], "blocked")
            self.ok("agent", "add", "des-claude", "--role", "design", "--vendor", "claude")
            text = self.ok("task", "release", task, "--vendors", "claude", "--note", "another make of model")
            self.assertIn("des-claude takes it up next", text)
            handed = self.task(task)
            self.assertEqual((handed["status"], handed["vendors"], handed["looked"]["sessions"]),
                             ("ready", ["claude"], parked["sessions"]), "a new author gets new tries")
            self.assertIn("Now: nothing", self.ok("next", "--agent", "des2"))  # an agent of another vendor
            packet = self.ok("next", "--agent", "des-claude")
            self.assertIn(f"continues {parked['assignee']}'s work on branch task/{task} (handed to claude)", packet)
            self.assertIn("### Findings to answer", packet, "the review it continues from is answered")
            self.assertIn("Try", (self.worktree("des-claude") / "docs/design/note.md").read_text(encoding="utf-8"))
            self.assertIsNone(board.stuck(self.office, self.task(task)))
            self.assertIn("vendors", [e for e in self.office.events() if e["kind"] == "task.release"][-1])

    def test_sessions_that_move_nothing_are_not_started_a_third_time(self) -> None:
        task = self.new_task(brief=scripted(idle=True))
        text = self.run_loop()
        self.assertEqual(self.task(task)["status"], "doing")
        self.assertEqual(self.task(task)["sessions"], 2)
        self.assertIn("des: DES-1 no delivery", text)
        self.assertIn("that moved nothing (2 of 2)", text)
        self.assertIn("DES-1 (engine, design): doing: des ended 2 sessions on it without a delivery", text)
        self.assertIn("nothing more moves without a person", text)
        self.assertEqual(len(self.state()["sessions"]), 2)

    def test_a_reviewer_without_a_verdict_is_left_alone_too(self) -> None:
        task = self.new_task(brief=scripted(silent=True))
        text = self.run_loop()
        self.assertEqual(self.task(task)["status"], "delivered")
        self.assertIn("rev2: DES-1 no verdict", text)
        self.assertIn("delivered: rev2 ended 2 sessions on it without a verdict", text)
        self.assertEqual(self.task(task)["reviewSessions"], 2)

    def test_a_rehearsal_says_what_a_run_would_only_park(self) -> None:
        """2026-12-22: it promised another session for a task that had taken four times what its risk allows."""
        task = self.new_task()
        self.ok("next", "--agent", "des")
        with self.office.change():
            board.add_cost(self.office, task, 60, {"in": 31_000_000, "cached": 0, "out": 5}, None)
        text = self.run_loop("--dry-run")
        self.assertIn(f"{task} would be parked for the director: it has taken 31 M tokens", text)
        self.assertNotIn(f"would continue {task}", text)
        self.assertEqual(self.task(task)["status"], "doing", "a rehearsal changes nothing")

    def test_a_rehearsal_starts_nothing(self) -> None:
        first = self.new_task()
        second = self.new_task(role="tools", title="A tool", paths=("tools/x.py",))
        text = self.run_loop("--dry-run")
        self.assertIn(f"des would claim {first}: Write the note, session 1 of 4", text)
        self.assertIn(f"{second}: ready: no tools agent takes part in this run", text)
        self.assertIn("bounds: 12 sessions, 8 hours, 100 M tokens, 2 at a time, 4 sessions a task", text)
        self.assertEqual(self.task(first)["status"], "ready")
        self.assertNotIn("launch", [event["kind"] for event in self.office.events()])
        self.assertIn("no agent takes part", self.refused("run"))
        self.assertIn("no task NONE-1", self.refused("run", "--only", "des", "--task", "NONE-1"))
        self.assertIn("no agent nobody", self.refused("run", "--only", "nobody"))


class Measuring(CrewCase):
    """The loop with a probe in the gate: a delivery that fails it goes back to its author."""

    RULES = json.dumps(RULES, indent=2) + "\n"
    FILES = {"tools/render.py": RENDER, "tools/compare.py": COMPARE, ".gitignore": "build*/\n__pycache__/\nout/\n",
             "docs/design/frame.json": json.dumps(BASE) + "\n"}

    def test_a_probe_that_fails_sends_the_author_round_again(self) -> None:
        slow, good = ({"docs/design/frame.json": json.dumps({**BASE, "ms": ms}) + "\n"} for ms in (16.0, 10.2))
        task = self.new_task(brief=scripted(sessions=[{"write": slow}, {"write": good}]))
        text = self.ok("run", "--only", "des", "rev2")
        done = self.task(task)
        self.assertEqual(done["status"], "merged", text)
        self.assertEqual(done["sessions"], 2)
        self.assertIn("des: DES-1 the gate after the session failed: probe frame", text)
        self.assertIn("frame time: 16 ms, baseline 10 ms (+60.0%): fail", text)
        self.assertIn("des: continue DES-1", text)
        self.assertIn("the baseline of frame is now", text)
        self.assertEqual(json.loads(git("show", "crew/main:docs/design/frame.json", cwd=self.repo))["ms"], 10.2)


class Scheduling(CrewCase):
    """What the loop decides, the sessions played by a function."""

    def setUp(self) -> None:
        super().setUp()
        self.calls: list[tuple[str, str]] = []
        self.together: list[set[str]] = []
        self.active: set[str] = set()
        self.guard = threading.Lock()
        self.lines: list[str] = []

    def session(self, moved: bool = False, seconds: float = 0.2, then=None):
        """A launcher whose sessions spend `seconds` and move nothing (or say they did)."""
        def launcher(office, agent: str, only=None, **_) -> dict:
            (task,) = only
            with self.guard:
                self.calls.append((agent, task))
                self.active.add(f"{agent}|{task}")
                self.together.append(set(self.active))
            time.sleep(seconds)
            if then:
                then(office, agent, task)
            with self.guard:
                self.active.discard(f"{agent}|{task}")
            return {"agent": agent, "task": task, "action": "claim", "exit": 0, "seconds": 3,
                    "tokens": {"in": 1000, "cached": 900, "out": 10}, "costUsd": 0.25, "progress": moved,
                    "outcome": "delivered" if moved else "no delivery", "settled": []}
        return launcher

    def go(self, launcher, **options) -> dict:
        return loop.run(self.office, "director", launcher=launcher, say=self.lines.append, **options)

    def two_tasks(self) -> tuple[str, str]:
        return (self.new_task(paths=("docs/design/a/**",)),
                self.new_task(title="Another note", paths=("docs/design/b/**",)))

    def test_no_task_is_given_twice_and_no_agent_two_sessions_at_once(self) -> None:
        first, second = self.two_tasks()
        state = self.go(self.session(), only=["des", "des2"], parallel=2)
        self.assertEqual(set(self.calls[:2]), {("des", first), ("des2", second)})
        for active in self.together:
            self.assertLessEqual(len(active), 2)
            self.assertEqual(len({entry.split("|")[0] for entry in active}), len(active), "one session an agent")
            self.assertEqual(len({entry.split("|")[1] for entry in active}), len(active), "one agent a task")
        # Each agent tries each task twice, then nothing is left to try.
        self.assertEqual(len(self.calls), 8)
        self.assertEqual(state["ended"], "nothing more moves without a person")
        self.assertEqual(state["totals"], {"seconds": 24, "in": 8000, "cached": 7200, "out": 80, "usd": 2.0})
        self.assertIn("sessions: 8 (24 s, tokens 8 k in (7 k from the cache), 80 out, $2.00)", "\n".join(self.lines))

    def test_one_at_a_time_when_told_so(self) -> None:
        self.two_tasks()
        self.go(self.session(), only=["des", "des2"], parallel=1, sessions=3)
        self.assertTrue(all(len(active) == 1 for active in self.together))
        self.assertEqual(len(self.calls), 3)

    def test_a_run_keeps_to_its_tasks_and_its_sessions(self) -> None:
        first, second = self.two_tasks()
        state = self.go(self.session(), only=["des", "des2"], tasks={second}, sessions=1)
        self.assertEqual(self.calls, [("des", second)])
        self.assertEqual(state["ended"], "its 1 sessions are spent")
        self.assertEqual(self.task(first)["status"], "ready")
        text = "\n".join(self.lines)
        self.assertNotIn(first + " ", text)
        self.assertIn(f"{second} (engine, design): ready: waits for a session", text)

    def test_a_run_keeps_to_its_tokens(self) -> None:
        """2026-12-21: a day's runs took 400 M tokens, and nothing they made was merged."""
        self.two_tasks()
        state = self.go(self.session(), only=["des"], tokens=0.002)  # each session takes 1000
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(state["ended"], "it has taken 2 k tokens of its 0.002 M")
        self.calls.clear()
        self.go(self.session(), only=["des"], tokens=0)  # any number: until nothing is left to try
        self.assertEqual(len(self.calls), 4)

    def test_two_reviewers_read_a_high_risk_delivery_side_by_side(self) -> None:
        task = self.delivered(risk="high")
        self.go(self.session(), only=["rev", "rev2"], parallel=2, sessions=2)
        self.assertEqual(set(self.calls), {("rev", task), ("rev2", task)})
        self.assertIn({f"rev|{task}", f"rev2|{task}"}, self.together)

    def test_one_reviewer_is_enough_for_the_rest(self) -> None:
        task = self.delivered()
        self.go(self.session(), only=["rev", "rev2"], parallel=2, sessions=1)
        self.assertEqual([name for _, name in self.calls], [task])
        self.assertTrue(all(len(active) == 1 for active in self.together))

    def test_stop_ends_it_after_the_running_sessions(self) -> None:
        self.new_task()
        asked: list[bool] = []
        state = self.go(self.session(then=lambda office, agent, task: asked.append(
            loop.request_stop(office, "director", "enough for today"))), only=["des"])
        self.assertEqual(asked, [True])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(state["ended"], "stopped (`crew stop`)")
        self.assertFalse(loop.request_stop(self.office, "director"), "no run is going any more")
        self.assertIn("run.stop", [event["kind"] for event in self.office.events()])
        # The next run is not stopped by what the last one was told.
        self.calls.clear()
        self.go(self.session(), only=["des"], sessions=1)
        self.assertEqual(len(self.calls), 1)

    def test_its_hours_end_it(self) -> None:
        self.new_task()
        state = self.go(self.session(seconds=0.3), only=["des"], hours=0.25 / 3600)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(state["ended"], "its 6.94444e-05 hours are over")

    def test_two_runs_do_not_go_at_once(self) -> None:
        self.new_task()
        refused: list[str] = []

        def second(office, agent, task) -> None:
            try:
                loop.run(office, "director", only=["des"], launcher=self.session(), say=lambda _: None)
            except Exception as error:  # noqa: BLE001
                refused.append(str(error))

        self.go(self.session(then=second), only=["des"], sessions=1)
        self.assertEqual(len(refused), 1)
        self.assertIn("another `crew run` is going", refused[0])

    def tool_change(self, approve: bool = True) -> str:
        """A delivered change of the crew's own code, in review with `rev` (and approved)."""
        task = self.new_task(role="tools", title="A note in the crew's tools", paths=("tools/crew/note.md",))
        self.ok("next", "--agent", "tool")
        self.write("tools/crew/note.md", "# A note\n", self.worktree("tool"))
        self.deliver("tool", task)
        self.ok("next", "--agent", "rev")
        if approve:
            self.review("rev", task)
        return task

    def test_a_change_of_the_crews_tools_merges_when_no_session_runs(self) -> None:
        tools = self.tool_change(approve=False)
        self.assertTrue(loop.touches_tools(self.office, self.task(tools)))
        design = self.new_task()
        self.assertFalse(loop.touches_tools(self.office, self.task(design)))
        seen: list[str] = []

        def during(office, agent, task) -> None:
            self.review("rev", tools)  # it is approved while a session runs
            time.sleep(0.6)
            seen.append(board.load(office, tools)["status"])  # and not merged under that session

        with mock.patch.object(loop, "POLL", 0.05):
            state = self.go(self.session(then=during), only=["des"], sessions=1)
        self.assertEqual(seen, ["approved"])
        self.assertEqual(self.task(tools)["status"], "merged")
        self.assertTrue(state.get("restart"))
        self.assertEqual(state["ended"], loop.RESTART)
        self.assertEqual(self.calls, [("des", design)], "no session starts between the merge and the new process")
        text = "\n".join(self.lines)
        self.assertIn(f"{tools} changes the crew's own tools: it merges when the running sessions have ended", text)
        self.assertIn("the office's tools are now", text)
        # What the run has spent goes on with it.
        self.calls.clear()
        carried = json.loads(loop.state_file(self.office).read_text(encoding="utf-8"))
        again = self.go(self.session(), only=["des"], sessions=1, carried=carried)
        self.assertEqual(self.calls, [], "its one session is spent")
        self.assertEqual(again["merged"], {tools: self.task(tools)["merged"]})
        self.assertEqual(again["ended"], "its 1 sessions are spent")

    def test_a_stop_holds_although_the_tools_changed(self) -> None:
        tools = self.tool_change()
        real = loop.merge_tasks

        def merging(office, by, tasks, **options) -> dict:
            self.assertTrue(loop.request_stop(office, "director", "enough"))  # asked while the merge is in flight
            return real(office, by, tasks, **options)

        with mock.patch.object(loop, "merge_tasks", merging):
            state = self.go(self.session(), only=["des"])
        self.assertEqual(self.task(tools)["status"], "merged")
        self.assertEqual(state["ended"], "stopped (`crew stop`)")
        self.assertFalse(state.get("restart"), "no new process goes on with a run that was told to stop")
        # A run that does go on as a new process keeps a stop that was asked meanwhile.
        self.new_task()
        self.assertTrue(loop.stop_file(self.office).exists())
        again = self.go(self.session(), only=["des"], carried=state)
        self.assertEqual(again["ended"], "stopped (`crew stop`)")
        self.assertEqual(self.calls, [])

    def test_a_stop_asked_between_the_two_processes_holds(self) -> None:
        self.tool_change()
        state = self.go(self.session(), only=["des"])  # nothing runs: the tools merge, and the run hands over
        self.assertTrue(state.get("restart"))
        self.new_task()
        self.assertTrue(loop.request_stop(self.office, "director", "enough"), "the run is about to go on")
        again = self.go(self.session(), only=["des"], carried=state)
        self.assertEqual(again["ended"], "stopped (`crew stop`)")
        self.assertEqual(self.calls, [])
        self.assertFalse(loop.request_stop(self.office, "director"), "and now no run is going")

    def test_a_session_that_fails_in_an_unforeseen_way_does_not_end_the_run(self) -> None:
        first, second = self.two_tasks()

        def launcher(office, agent: str, only=None, **_) -> dict:
            (task,) = only
            self.calls.append((agent, task))
            if task == first:
                raise PermissionError("a folder some program stands in")
            return self.session(moved=True)(office, agent, only=only)

        state = self.go(launcher, only=["des", "des2"], sessions=3)
        self.assertIn("PermissionError: a folder some program stands in", "\n".join(self.lines))
        self.assertIn(second, {task for _, task in self.calls})
        self.assertTrue(state["ended"])

    def test_an_answer_is_worth_new_sessions_also_without_a_limit(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        with self.office.change():
            for _ in range(3):
                board.note_session(self.office, task, "work")
        with mock.patch.object(board, "session_limit", return_value=0):  # any number of sessions a task
            with self.office.change():
                board.park(self.office, "launcher", task, "asked the director something")
            self.ok("unblock", task, "--agent", "director", "--note", "here is the answer")
            self.assertIsNone(board.stuck(self.office, self.task(task)))
        with self.office.change():  # what a task may take is counted from the director's answer
            for _ in range(3):
                board.note_session(self.office, task, "work")
        self.assertIsNone(board.stuck(self.office, self.task(task)))
        with self.office.change():
            board.note_session(self.office, task, "work")
        self.assertIn("7 sessions have worked on it", board.stuck(self.office, self.task(task)))

    def test_a_merge_that_brings_no_commit_installs_nothing(self) -> None:
        tools = self.tool_change()
        self.assertIn("the office's tools are now", self.ok("merge", tools))  # the head now changed the tools
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# A note\n", self.worktree("des"))
        self.deliver("des", task)
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        head = self.office.repo("engine").head()
        # A task whose result is its report: the merge brings nothing, and the head stays the tools' commit.
        with mock.patch.object(loop.gitops, "merge_task", return_value=(True, head)), \
                mock.patch.object(loop.gitops, "install_tools") as install:
            done = loop.merge_tasks(self.office, "director", [{"id": task}], say=self.lines.append)
        self.assertEqual(done["merged"], {task: head})
        self.assertIsNone(done["installed"], "nothing new came in: no session's tools change under it")
        install.assert_not_called()

    def test_a_line_is_appended_under_the_offices_lock_whoever_holds_it(self) -> None:
        office = self.office
        lock = office.dir / "crew.lock"
        held: list[bool] = []

        def appending(path, record) -> None:
            held.append(store.holding(lock))
            store.append_line(path, record)

        with mock.patch.object(office_module, "append_line", appending), \
                mock.patch.object(mail, "append_line", appending):
            office.event("test.outside")  # a thread of the loop, a probe's baseline: no lock is held
            mail.send(office, "director", "des", "a word from outside the lock")
            with office.change():
                office.event("test.inside")  # taken once: a file lock cannot be taken twice
                mail.send(office, "director", "des", "a word from inside it")
        self.assertEqual(held, [True] * 6)  # two events, and two mails with their line and their event
        self.assertFalse(store.holding(lock))
        kinds = [event["kind"] for event in office.events()]
        self.assertIn("test.outside", kinds)
        self.assertIn("test.inside", kinds)

    def test_the_command_goes_on_as_a_new_process_after_the_tools_changed(self) -> None:
        tools = self.tool_change()
        text = self.ok("run", "--only", "rev2", "--sessions", "2")
        self.assertEqual(self.task(tools)["status"], "merged")
        self.assertIn(loop.RESTART, text)
        self.assertEqual(text.count("crew run: ended after"), 2, text)
        self.assertIn("nothing more moves without a person", text)

    def test_what_stands_still_is_explained(self) -> None:
        waiting = self.new_task(paths=("docs/design/first/**",))
        draft = self.new_task(title="A draft", paths=("docs/design/draft/**",), draft=True)
        later = self.new_task(title="After the first", paths=("docs/design/later/**",), deps=[waiting])
        human = self.new_task(title="A person looks", paths=("docs/design/look/**",),
                              accept=("human: it reads well",), priority=0)
        self.ok("next", "--agent", "des2")
        self.write("docs/design/look/a.md", "# A\n", self.worktree("des2"))
        self.deliver("des2", human)
        self.ok("next", "--agent", "rev")
        self.review("rev", human)
        state = loop.run(self.office, "director", only=["des"], dry_run=True, say=self.lines.append)
        self.assertEqual(self.calls, [])
        everything = board.all_tasks(self.office)
        why = {task["id"]: loop.standing(self.office, task, ["des"], state["stalls"], everything, True)
               for task in everything}
        self.assertEqual(why[waiting], "ready: waits for a session")
        self.assertIn("a draft", why[draft])
        self.assertEqual(why[later], f"ready: it waits for {waiting}")
        self.assertEqual(why[human], "approved, not merged: a person has yet to judge A1")
        self.ok("verdict", human, "A1", "--accept")
        merged = self.go(self.session(), only=["rev2"])  # a reviewer with nothing to review: merges only
        self.assertIn(human, merged["merged"])
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    import unittest

    unittest.main()
