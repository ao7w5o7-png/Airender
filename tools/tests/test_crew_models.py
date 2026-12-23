"""Which model works on what, and what the vendors' accounts have left for it."""

from __future__ import annotations

import datetime
import json
import os
import time
import unittest
from pathlib import Path
from unittest import mock

from crewtest import CrewCase

from crew import board, dashboard, launch, limits, loop, models  # noqa: E402

NOW = datetime.datetime(2026, 12, 23, 2, 20).timestamp()
HOUR = 3600.0
USAGE = """You are currently using your subscription to power your Claude Code usage

Current session: 6% used · 1h 51m of 5h · resets Dec 23, 5:30am (Asia/Taipei)
Current week (all models): 7% used · day 1 of 7 · resets Dec 29, 6pm (Asia/Taipei)
Current week (Fable): 0% used · resets Dec 29, 6pm (Asia/Taipei)

What's contributing to your usage?
  89%  Save max effort for hard tasks
"""


def at(*moment: int) -> float:
    return datetime.datetime(*moment).timestamp()


def week(used: float, days: float, now: float = NOW, **more) -> dict:
    """A week's window with that much used and that many days to go."""
    return {"name": "week", "used": used, "minutes": limits.WEEK, "resets": now + days * 24 * HOUR, **more}


def account(state: str, share: float = 1.0, until: float | None = None) -> dict:
    return {"state": state, "share": share, "until": until, "text": f"{state}, for the test"}


class Readings(unittest.TestCase):
    """What each vendor says of its windows, in its own words."""

    def test_the_command_lines_usage(self) -> None:
        self.assertEqual(limits.from_usage(USAGE, NOW), [
            {"name": "5 hours", "used": 0.06, "minutes": 300, "resets": at(2026, 12, 23, 5, 30)},
            {"name": "week", "used": 0.07, "minutes": 10080, "resets": at(2026, 12, 29, 18, 0)},
            {"name": "week", "used": 0.0, "minutes": 10080, "resets": at(2026, 12, 29, 18, 0), "model": "fable"}])
        self.assertEqual(limits.from_usage("Current session: 3% used", NOW),
                         [{"name": "5 hours", "used": 0.03, "minutes": 300, "resets": None}], "without its end")
        self.assertEqual(limits.from_usage("ok", NOW), [], "a model's answer is no reading")

    def test_a_time_without_its_year_is_the_coming_one(self) -> None:
        self.assertEqual(limits.moment("5:30am", NOW), at(2026, 12, 23, 5, 30))
        self.assertEqual(limits.moment("1am", NOW), at(2026, 12, 24, 1, 0))
        self.assertEqual(limits.moment("Jan 2, 6pm", NOW), at(2027, 1, 2, 18, 0))
        self.assertIsNone(limits.moment("soon", NOW))

    def test_a_claude_sessions_events(self) -> None:
        def event(used: float) -> str:
            return json.dumps({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "unifiedWindows": {
                "five_hour": {"utilization": used, "resetsAt": 1797957000},
                "seven_day": {"utilization": 0.04, "resetsAt": 1798538400}}}})

        text = "\n".join(['{"type":"system"}', event(0.07), '{"type":"assistant"}', event(0.08), event(0.09)[:-9]])
        self.assertEqual(limits.from_stream(text), [
            {"name": "5 hours", "used": 0.08, "minutes": 300, "resets": 1797957000},
            {"name": "week", "used": 0.04, "minutes": 10080, "resets": 1798538400}], "the last whole one holds")
        self.assertEqual(limits.from_stream('{"type":"result"}'), [])

    def test_a_codex_sessions_record(self) -> None:
        def event(primary: dict | None) -> str:
            return json.dumps({"type": "event_msg", "payload": {"type": "token_count", "rate_limits": {
                "primary": primary, "secondary": None}}})

        text = "\n".join([event({"used_percent": 70.0, "window_minutes": 10080, "resets_at": 1798338348}),
                          event(None), event({"used_percent": 71.0})[:-9]])
        self.assertEqual(limits.from_rollout(text),
                         [{"name": "week", "used": 0.7, "minutes": 10080, "resets": 1798338348}])

    def test_only_the_end_of_a_long_record_is_read(self) -> None:
        folder = Path(self.enterContext(__import__("tempfile").TemporaryDirectory()))
        record = folder / "rollout.jsonl"
        record.write_bytes(b"first line\nsecond line\nthird line\n")
        self.assertEqual(limits.tail(record), "first line\nsecond line\nthird line\n")
        with mock.patch.object(limits, "TAIL", 16):
            self.assertEqual(limits.tail(record), "third line\n", "not the line it begins in")


class Judging(unittest.TestCase):
    """What a window's figures mean for the next session."""

    RULES = {"reserve": 0.1, "ample": 0.75}

    def state(self, *windows: dict) -> str:
        return limits.judge(list(windows), self.RULES, NOW)["state"]

    def test_a_week_is_judged_by_its_time(self) -> None:
        self.assertEqual(self.state(week(0.07, 6.7)), "ample")
        self.assertEqual(self.state(week(0.70, 4.3)), "low", "30% for 61% of the week")
        self.assertEqual(self.state(week(0.70, 1.0)), "ample", "what is left is lost tomorrow")
        self.assertEqual(self.state(week(0.92, 1.0)), "out", "the last tenth is the person's")
        self.assertEqual(self.state(week(0.99, -0.1)), "ample", "it has begun anew since it was read")
        self.assertEqual(self.state(), "unknown")

    def test_a_short_window_only_stops_what_would_overrun_it(self) -> None:
        def short(used: float) -> dict:
            return {"name": "5 hours", "used": used, "minutes": 300, "resets": NOW + 4 * HOUR}

        self.assertEqual(self.state(short(0.6), week(0.1, 6)), "ample")
        judged = limits.judge([short(0.95), week(0.1, 6)], self.RULES, NOW)
        self.assertEqual((judged["state"], judged["until"]), ("out", NOW + 4 * HOUR))
        self.assertIn("5% of the 5 hours left, 4 h 0 min to go; 90% of the week left, 6 d 0 h to go", judged["text"])

    def test_a_window_of_one_model_counts_for_that_model(self) -> None:
        judged = limits.judge([week(0.1, 6), week(1.0, 5, model="sonnet"), week(0.2, 5, model="opus")],
                              self.RULES, NOW)
        self.assertEqual((judged["state"], judged["without"]), ("ample", ["sonnet"]))
        self.assertIn("sonnet's own week is used up", judged["text"])


class Choosing(CrewCase):
    """Difficulty, setbacks and accounts turned into a model and an agent."""

    AGENTS = (("eng-claude", "engine", "claude"), ("eng-codex", "engine", "codex"), ("rev-claude", "review", "claude"),
              ("rev-codex", "review", "codex"), ("des", "design", "mock"), ("rev2", "review", "mock"))
    ROOM = {"claude": account("ample"), "codex": account("ample")}
    CODEX_LOW = {"claude": account("ample"), "codex": account("low", 0.5)}
    CLAUDE_LOW = {"claude": account("low", 0.4), "codex": account("ample")}

    def engine_task(self, name: str = "a", **options) -> str:
        return self.new_task("engine", f"Mend {name}", (f"src/{name}/**",), **options)

    def ran(self, agent: str, task_id: str, action: str = "claim", **changes) -> str:
        return models.words(models.choose(self.office, agent, {**self.task(task_id), **changes}, action))

    def planned(self, tasks: list[str], accounts: dict, running=(), stalls: dict | None = None) -> list[tuple]:
        team = loop.participants(self.office, None, None, set(tasks))
        state = {**loop.new_state(self.office, "director", set(tasks), team, 2, 0, 0, True), "stalls": stalls or {}}
        return [(agent, task["id"], action) for agent, task, action in
                loop.plan(self.office, state, list(running), accounts)]

    def hold(self, agent: str, task_id: str, **changes) -> None:
        """The task as if `agent` had it."""
        board.save(self.office, {**self.task(task_id), "assignee": agent, **changes})

    def test_a_task_gets_the_model_it_needs(self) -> None:
        easy, medium, hard = (self.engine_task(name, difficulty=name) for name in board.DIFFICULTIES)
        self.assertEqual([self.ran("eng-claude", task) for task in (easy, medium, hard)],
                         ["haiku, high effort", "sonnet, high effort", "opus, xhigh effort"])
        self.assertEqual([self.ran("eng-codex", task) for task in (easy, medium, hard)],
                         ["gpt-6.1-terra, high effort", "gpt-6.2-sol, high effort", "gpt-6.3-astra, xhigh effort"])
        self.assertEqual(self.ran("eng-claude", self.engine_task("b", risk="low")), "haiku, high effort",
                         "where nobody said how hard it is, its risk does")
        self.assertEqual(self.ran("eng-claude", self.engine_task("c", risk="high", difficulty="easy")),
                         "sonnet, high effort", "a mistake there is dear")
        self.assertEqual(self.ran("rev-claude", easy, "review", assignee="eng-codex"), "sonnet, high effort",
                         "no light model reads another's work")
        self.assertEqual(self.ran("eng-claude", easy, effort="max"), "haiku, max effort")

    def test_what_a_session_did_not_bring_through_goes_to_a_stronger_model(self) -> None:
        def models_of(task: str, action: str, sessions: range) -> list[str]:
            agent = "rev-codex" if action == "review" else "eng-claude"
            return [self.ran(agent, task, action, assignee="eng-claude", sessions=count).split(",")[0]
                    for count in sessions]

        easy, medium = self.engine_task("a", difficulty="easy"), self.engine_task("b", difficulty="medium")
        self.assertEqual(models_of(easy, "answer", range(5)), ["haiku", "sonnet", "sonnet", "opus", "opus"])
        self.assertEqual(models_of(medium, "answer", range(3)), ["sonnet", "sonnet", "opus"])
        self.assertEqual(models_of(medium, "review", range(1, 4)), ["gpt-6.2-sol", "gpt-6.2-sol", "gpt-6.3-astra"],
                         "the grade of the session it reads")
        self.assertEqual(models_of(easy, "review", range(1, 5)), ["gpt-6.2-sol"] * 3 + ["gpt-6.3-astra"],
                         "and never a light one")

    def test_a_model_whose_own_window_is_used_up_is_passed_over(self) -> None:
        medium, hard = self.engine_task("a", difficulty="medium"), self.engine_task("b", difficulty="hard")
        now = time.time()
        limits.keep(self.office, {"claude": [week(0.1, 6, now), week(1.0, 5, now, model="sonnet")]}, now)
        self.assertEqual(self.ran("eng-claude", medium), "opus, high effort")
        limits.keep(self.office, {"claude": [week(0.1, 6, now), week(1.0, 5, now, model="opus")]}, now)
        self.assertEqual(self.ran("eng-claude", hard), "sonnet, xhigh effort")

    def test_a_model_kept_for_an_agent_holds(self) -> None:
        task = self.engine_task(difficulty="easy")
        self.ok("agent", "edit", "eng-claude", "--model", "opus")
        self.assertEqual(self.ran("eng-claude", task), "opus, high effort")
        self.ok("agent", "edit", "eng-claude", "--model", "")
        self.assertEqual(self.ran("eng-claude", task), "haiku, high effort")
        self.assertEqual(models.choose(self.office, "eng-claude", self.task(task), "claim", "fable")["model"], "fable")
        self.assertEqual(models.choose(self.office, "des", None, "idle"), {"model": "", "effort": "high"},
                         "a vendor without grades runs on its default")

    def test_a_new_task_goes_to_the_account_with_room(self) -> None:
        hard = self.engine_task(difficulty="hard")
        self.assertEqual(self.planned([hard], self.ROOM), [("eng-claude", hard, "claim")])
        self.assertEqual(self.planned([hard], {}), [("eng-claude", hard, "claim")], "nothing known stops nothing")
        self.assertEqual(self.planned([hard], self.CLAUDE_LOW), [("eng-codex", hard, "claim")])
        both = {"claude": account("low", 0.4), "codex": account("low", 0.6)}
        self.assertEqual(self.planned([hard], both), [("eng-codex", hard, "claim")], "the one with more for its time")
        gone = {"claude": account("out", 0.0, NOW), "codex": account("low", 0.2)}
        self.assertEqual(self.planned([hard], gone), [("eng-codex", hard, "claim")])
        nothing = {"claude": account("out", 0.0, NOW), "codex": account("out", 0.0, NOW)}
        self.assertEqual(self.planned([hard], nothing), [])
        self.ok("task", "edit", hard, "--vendors", "claude")
        self.assertEqual(self.planned([hard], self.CLAUDE_LOW), [("eng-claude", hard, "claim")], "the director's word")

    def test_much_to_read_that_is_not_hard_goes_to_the_other_account(self) -> None:
        bulk = self.engine_task(difficulty="medium", bulk=True)
        self.assertEqual(self.planned([bulk], self.ROOM), [("eng-codex", bulk, "claim")])
        self.assertEqual(self.planned([bulk], self.CODEX_LOW), [("eng-claude", bulk, "claim")])
        self.ok("task", "edit", bulk, "--difficulty", "hard")
        self.assertEqual(self.planned([bulk], self.ROOM), [("eng-claude", bulk, "claim")])
        self.ok("task", "edit", bulk, "--difficulty", "easy", "--no-bulk")
        self.assertEqual(self.planned([bulk], self.ROOM), [("eng-claude", bulk, "claim")])

    def test_two_tasks_go_side_by_side_unless_an_account_runs_short(self) -> None:
        first, second = self.engine_task("a"), self.engine_task("b")
        self.assertEqual(self.planned([first, second], self.ROOM),
                         [("eng-claude", first, "claim"), ("eng-codex", second, "claim")])
        self.assertEqual(self.planned([first, second], self.CODEX_LOW), [("eng-claude", first, "claim")])
        running = [{"kind": "session", "agent": "eng-claude", "task": first, "action": "claim"}]
        self.hold("eng-claude", first, status="doing")
        self.assertEqual(self.planned([first, second], self.ROOM, running), [("eng-codex", second, "claim")])
        self.assertEqual(self.planned([first, second], self.CODEX_LOW, running), [], "it waits for the one with room")
        worn = {f"eng-claude|{second}": loop.STALLS}
        self.assertEqual(self.planned([first, second], self.CODEX_LOW, running, worn), [("eng-codex", second, "claim")],
                         "not for one that got nowhere with it")
        self.assertEqual(self.planned([second], self.CODEX_LOW), [("eng-codex", second, "claim")],
                         "nor for one that holds a task outside the run")

    def test_a_review_goes_where_there_is_room_and_there_to_another_vendor_first(self) -> None:
        task = self.engine_task()
        self.hold("eng-claude", task, status="delivered", head="x", deliveries=1)
        self.ok("agent", "retire", "rev2")
        self.assertEqual(self.planned([task], self.ROOM), [("rev-codex", task, "review")])
        self.assertEqual(self.planned([task], self.CODEX_LOW), [("rev-claude", task, "review")],
                         "its author's vendor, and not its author")
        gone = {"claude": account("ample"), "codex": account("out", 0.0, NOW)}
        self.assertEqual(self.planned([task], gone), [("rev-claude", task, "review")])
        self.hold("eng-codex", task, status="delivered", head="x", deliveries=1)
        self.assertEqual(self.planned([task], self.ROOM), [("rev-claude", task, "review")])

    def test_a_reader_who_works_elsewhere_is_not_waited_for(self) -> None:
        task = self.engine_task()
        self.hold("eng-claude", task, status="delivered", head="x", deliveries=1)
        self.ok("agent", "retire", "rev2")
        roster = self.office.agents()
        roster["rev-codex"]["repos"] = ["another"]
        with mock.patch("crew.office.Office.agents", return_value=roster):
            self.assertEqual(self.planned([task], self.ROOM), [("rev-claude", task, "review")])

    def test_a_run_waits_for_the_account_that_helps(self) -> None:
        task = self.engine_task()
        state = loop.new_state(self.office, "director", {task}, ["eng-claude", "eng-codex"], 2, 0, 0, True)
        gone = {"claude": account("out", 0.0, NOW + HOUR), "codex": account("out", 0.0, NOW + 9 * HOUR)}
        with mock.patch.object(limits, "accounts", return_value=gone):
            self.assertEqual(loop.waits_for(self.office, state), (NOW + HOUR, "claude"))
            self.ok("task", "edit", task, "--vendors", "codex")
            self.assertEqual(loop.waits_for(self.office, state), (NOW + 9 * HOUR, "codex"))
            self.hold("eng-codex", task, status="merged")
            self.assertIsNone(loop.waits_for(self.office, state), "nothing waits")

    def test_two_readers_read_side_by_side(self) -> None:
        task = self.engine_task(risk="high")
        self.hold("eng-claude", task, status="delivered", head="x", deliveries=1)
        claude, codex, other = ((name, task, "review") for name in ("rev-claude", "rev-codex", "rev2"))
        self.assertEqual(self.planned([task], self.ROOM), [codex, other], "both of another make than the author")
        running = [{"kind": "session", "agent": "rev-codex", "task": task, "action": "review"}]
        self.assertEqual(self.planned([task], self.ROOM, running), [other])
        self.ok("agent", "retire", "rev2")
        self.assertEqual(self.planned([task], self.ROOM), [claude, codex], "none waits for the better one")
        self.assertEqual(self.planned([task], self.ROOM, running), [claude])

    def test_answers_go_back_to_who_raised_the_findings(self) -> None:
        task = self.engine_task()
        review = {"n": 1, "by": "rev-claude", "vendor": "claude", "verdict": "changes", "head": "x", "delivery": 1,
                  "scope": "full", "at": "2026-12-23T02:00:00", "findings": {"F1": "It leaks"}, "notes": {},
                  "settled": []}
        self.hold("eng-claude", task, status="delivered", head="y", deliveries=2, reviews=[review])
        self.assertEqual(self.planned([task], self.ROOM), [("rev-claude", task, "review")],
                         "though it shares the author's vendor")

    def test_named_tasks_bring_everyone_who_could_do_them(self) -> None:
        task = self.engine_task()
        self.assertEqual(set(loop.participants(self.office, None, None, {task})),
                         {"eng-claude", "eng-codex", "rev-claude", "rev-codex", "rev2"})
        self.assertEqual(loop.participants(self.office, ["eng-codex"], None, {task}), ["eng-codex"])
        self.assertEqual(loop.participants(self.office, None, None), [], "a run over the whole board: only `auto`")

    def test_a_plan_says_how_hard_its_tasks_are(self) -> None:
        plan = {"repo": "engine", "tasks": [{"key": "a", "role": "design", "title": "A", "paths": ["docs/design/a.md"],
                                             "accept": ["it is there"], "difficulty": "hard", "bulk": True,
                                             "readers": 2}]}
        self.ok("plan", "apply", self.write("plan.json", json.dumps(plan)))
        self.assertEqual((self.task("DES-1")["difficulty"], self.task("DES-1")["bulk"]), ("hard", True))
        self.assertIn("difficulty hard, much to read | readers 2", self.ok("task", "show", "DES-1"))
        plan["tasks"][0]["difficulty"] = "impossible"
        text = self.refused("plan", "apply", self.write("plan.json", json.dumps(plan)))
        self.assertIn("difficulty is one of easy", text)


class Accounts(CrewCase):
    """A run and a launcher that keep to what the accounts have left."""

    def out(self, seconds: float, vendor: str = "mock"):
        return mock.patch.object(limits, "accounts", return_value={vendor: account("out", 0.0, time.time() + seconds)})

    def test_a_reading_is_kept_for_some_minutes(self) -> None:
        office = self.office
        for vendor in ("claude", "codex"):
            limits.forget(office, vendor)
        claude = mock.Mock(side_effect=lambda office, now: [week(0.2, 5, now)])
        codex = mock.Mock(side_effect=OSError("no such program"))
        with mock.patch.dict(limits.ASK, {"claude": claude, "codex": codex}):
            self.assertEqual(limits.accounts(office, NOW)["claude"]["state"], "ample")
            self.assertEqual(limits.accounts(office, NOW + 60)["codex"]["state"], "unknown", "a vendor may not answer")
            self.assertEqual(claude.call_count, 1)
            limits.accounts(office, NOW + 3600)
            self.assertEqual(claude.call_count, 2)
            limits.forget(office, "claude")
            limits.accounts(office, NOW + 3601)
            self.assertEqual((claude.call_count, codex.call_count), (3, 2), "a session has spent something of its own")
            claude.side_effect = limits.subprocess.TimeoutExpired("claude", 60)
            text = limits.accounts(office, NOW + 3601 + 7200)["claude"]["text"]
            self.assertIn("80% of the week left", text, "what was known holds until it answers again")
            self.assertIn("read 2 h 0 min ago", text)

    def test_claude_is_read_from_the_session_that_just_ran_or_asked(self) -> None:
        office = self.office
        event = {"type": "rate_limit_event", "rate_limit_info": {"unifiedWindows": {
            "seven_day": {"utilization": 0.5, "resetsAt": 5}}}}
        log = self.write("office/log/rev/1.log", json.dumps(event) + "\n", self.root)
        answer = mock.Mock(returncode=0, stdout=json.dumps({"result": USAGE}))
        with mock.patch.object(limits.shutil, "which", return_value="claude"), \
                mock.patch.object(limits.subprocess, "run", return_value=answer) as run:
            os.utime(log, (NOW - 60, NOW - 60))
            self.assertEqual(limits.ask_claude(office, NOW), [
                {"name": "week", "used": 0.5, "minutes": 10080, "resets": 5}])
            run.assert_not_called()
            os.utime(log, (NOW - HOUR, NOW - HOUR))
            self.assertEqual(len(limits.ask_claude(office, NOW)), 3, "what it was told is an hour old")
            argv = run.call_args.args[0]
            self.assertEqual((argv[2], argv[argv.index("--model") + 1]), ("/usage", "haiku"))
            answer.stdout = json.dumps({"result": "I do not know that command."})
            self.assertEqual(limits.ask_claude(office, NOW), [], "a model's answer is no reading")

    def test_codex_is_read_from_its_newest_record(self) -> None:
        for name, used, age in (("a", 10.0, 100), ("b", 40.0, 10), ("c", None, 0)):
            limit = {"used_percent": used, "window_minutes": 10080, "resets_at": 9} if used else None
            record = self.write(f"codex/sessions/2026/12/2{ord(name) - 96}/rollout-{name}.jsonl", json.dumps(
                {"payload": {"rate_limits": {"primary": limit}}}) + "\n", self.base)
            os.utime(record, (NOW - age, NOW - age))
        with mock.patch.dict(os.environ, {"CODEX_HOME": str(self.base / "codex")}):
            self.assertEqual([window["used"] for window in limits.ask_codex(self.office, NOW)], [0.4])

    def test_no_session_starts_on_the_persons_part(self) -> None:
        self.new_task()
        with self.out(HOUR):
            result = launch.launch(self.office, "des")
        self.assertIn("the person's", result["skipped"])
        self.assertNotIn("exit", result)
        self.assertEqual(self.task("DES-1")["status"], "ready")

    def test_a_run_ends_where_the_account_comes_back_too_late(self) -> None:
        self.new_task()
        with self.out(5 * HOUR):
            text = self.ok("run", "--only", "des", "rev2", "--hours", "1")
        self.assertIn("what is left of mock's account is the person's until", text)
        self.assertNotIn("des: claim", text)

    def test_a_run_waits_for_an_account_that_comes_back_in_time(self) -> None:
        self.new_task(brief="Do as the script says.\n\n```mock\n"
                            + json.dumps({"write": {"docs/design/note.md": "# Note\n"}}) + "\n```\n")
        back = time.time() + 3
        known = {"state": "out", "share": 0.0, "until": back, "text": "nothing"}
        shown = []

        def accounts(*_) -> dict:
            shown.append(dashboard.run_line(self.office) or "")
            return {"mock": known if time.time() < back else account("ample")}

        with mock.patch.object(limits, "accounts", side_effect=accounts):
            text = self.ok("run", "--only", "des", "rev2", "--hours", "1")
        self.assertIn("what is left of mock's account is the person's: the run goes on at", text)
        self.assertTrue(any("now: what is left of mock's account" in line for line in shown), "`status` says so too")
        self.assertEqual(self.task("DES-1")["status"], "merged", text)

    def test_a_session_its_account_cut_short_is_no_try_of_its_agent(self) -> None:
        state = loop.new_state(self.office, "director", None, ["des"], 1, 0, 0, True)
        job = {"agent": "des", "task": "DES-1", "action": "claim"}
        result = {"exit": 1, "vendor": "mock", "seconds": 5, "tokens": {"in": 10}, "progress": False}
        told: list[str] = []
        with self.out(HOUR):
            loop.settle(self.office, state, job, result, told.append)
        self.assertEqual(state["stalls"], {})
        self.assertIn("its account has nothing left for the crew", told[0])
        loop.settle(self.office, state, job, result, told.append)
        self.assertEqual(state["stalls"], {"des|DES-1": 1}, "with room left, it was one")

    def test_a_window_without_an_end_does_not_hold_for_ever(self) -> None:
        full = {"name": "week", "used": 0.95, "minutes": limits.WEEK, "resets": None}
        limits.keep(self.office, {"codex": [full]}, NOW)
        silent = mock.Mock(side_effect=OSError("no such program"))
        with mock.patch.dict(limits.ASK, {"claude": silent, "codex": silent}):
            self.assertEqual(limits.accounts(self.office, NOW + HOUR)["codex"]["until"], NOW + 7 * 24 * HOUR)
            self.assertEqual(limits.accounts(self.office, NOW + 8 * 24 * HOUR)["codex"]["state"], "ample")

    def test_an_account_that_runs_out_during_the_build_starts_no_session(self) -> None:
        self.new_task()
        now = {"mock": account("ample")}
        gone = {"mock": account("out", 0.0, time.time() + HOUR)}
        with mock.patch.object(limits, "accounts", side_effect=lambda *_: now), \
                mock.patch.object(launch, "warm_up", side_effect=lambda *_: now.update(gone)):
            result = launch.launch(self.office, "des")
        self.assertIn("the person's", result["skipped"])
        self.assertNotIn("exit", result)
        self.assertEqual(self.task("DES-1").get("sessions", 0), 0)

    def test_the_command_shows_the_accounts_and_what_a_task_would_get(self) -> None:
        now = time.time()
        limits.keep(self.office, {"claude": [week(0.07, 6.5, now)], "codex": [week(0.7, 4.3, now)]})
        text = self.ok("limits")
        self.assertRegex(text, r"claude +ample +93% of the week left, 6 d 1[12] h to go")
        self.assertRegex(text, r"codex +low +30% of the week left")
        self.assertRegex(text, r"easy +claude: haiku, high effort\n +medium +claude: sonnet, high effort\n"
                               r" +hard +claude: opus, xhigh effort")
        limits.keep(self.office, {"claude": [week(0.95, 6.5, now)], "codex": [week(0.1, 4.3, now)]})
        text = self.ok("limits")
        self.assertRegex(text, r"claude +out .*; the crew waits until \d\d \w+ \d\d:\d\d")
        self.assertRegex(text, r"hard +codex: gpt-6.3-astra, xhigh effort")

    def test_costs_name_the_models(self) -> None:
        task = self.new_task()
        for model, tokens, kind in (("haiku", 400_000, "work"), ("sonnet", 1_500_000, "work"),
                                    ("haiku", 100_000, "work"), ("gpt-6.1-sol", 900_000, "review")):
            board.add_cost(self.office, task, 60, {"in": tokens}, None, kind, model)
        self.assertIn("[haiku 500 k, sonnet 1.5 M, gpt-6.1-sol 900 k]", dashboard.costs_text(self.office))


if __name__ == "__main__":
    unittest.main()
