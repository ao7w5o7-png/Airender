"""Starting agents: each vendor's command line from its template, a scripted team end to end, the
commit taken for an agent whose sandbox cannot commit, and the guard that refuses edits outside a task."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from crewtest import ENGINE_RULES, CrewCase, git

from crew import buildtools, gitops, launch, locks, models, store  # noqa: E402

SCRIPT = "Write the note.\n\n```mock\n{script}\n```\n"


class Templates(CrewCase):
    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.object(launch, "resolve", lambda program: program)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_claude_reads_its_prompt_from_stdin_and_gets_the_guard(self) -> None:
        spec = launch.command_for(self.office, "rev", "engine")
        argv = spec["argv"]
        self.assertEqual(argv[:5], ["claude", "-p", "--output-format", "stream-json", "--verbose"])
        self.assertEqual(argv[argv.index("--permission-mode") + 1], "auto")
        self.assertIn((self.root / "office").as_posix(), argv)
        settings = json.loads(argv[argv.index("--settings") + 1])
        hook = settings["hooks"]["PreToolUse"][0]
        self.assertEqual(hook["matcher"], "Edit|Write|NotebookEdit")
        self.assertIn("guard --agent rev", hook["hooks"][0]["command"])
        self.assertIn("next --agent rev", spec["stdin"])
        self.assertNotIn("\n", spec["stdin"])
        self.assertEqual(spec["cwd"], str(self.worktree("rev")))
        self.assertEqual(spec["env"]["AIR_CREW_AGENT"], "rev")

    def test_a_reviewer_is_not_given_what_earlier_sessions_noted(self) -> None:
        """A vendor's program gives each new session the memory that others of the project wrote, its author's too."""
        self.ok("agent", "add", "eng2", "--role", "engine", "--vendor", "claude")
        self.ok("agent", "add", "rev3", "--role", "review", "--vendor", "codex")
        switch = "CLAUDE_CODE_DISABLE_AUTO_MEMORY"
        with mock.patch.dict(os.environ):
            os.environ.pop(switch, None)
            self.assertEqual(launch.command_for(self.office, "rev", "engine")["env"].get(switch), "1")
            self.assertNotIn(switch, launch.command_for(self.office, "eng2", "engine")["env"])
        self.assertIn("features.memories=false", launch.command_for(self.office, "rev3", "engine")["argv"])

    def test_a_session_carries_only_what_it_uses(self) -> None:
        """Every step reads the whole context again: the tools a session never calls, and what it read long ago."""
        argv = launch.command_for(self.office, "rev", "engine")["argv"]
        self.assertIn("--strict-mcp-config", argv, "no server of the person's own is loaded")
        self.assertEqual(argv[argv.index("--autocompact") + 1], "150000")
        tools = argv[argv.index("--tools") + 1].split(",")
        self.assertTrue({"Bash", "PowerShell", "Read", "Edit", "Write", "Glob", "Grep"} <= set(tools), tools)
        argv = launch.command_for(self.office, "eng", "engine")["argv"]
        self.assertIn("model_auto_compact_token_limit=150000", argv)

    def test_a_session_thinks_as_hard_as_its_task_asks(self) -> None:
        office = self.office
        for risk, effort in (("low", "high"), ("normal", "high"), ("high", "xhigh")):  # where no one said how hard
            self.assertEqual(models.effort(office, "des", {"risk": risk, "reviews": []}, "claim"), effort)
        task = self.delivered(risk="high")
        self.assertEqual(models.effort(office, "rev", self.task(task), "review"), "xhigh")
        self.assertEqual(models.effort(office, "des", None, "idle"), "high")
        for agent in ("rev", "rev2"):  # side by side
            self.ok("next", "--agent", agent)
        for agent in ("rev", "rev2"):
            self.review(agent, task, "changes")
        self.answer("des", task)
        self.assertEqual(models.effort(office, "rev", self.task(task), "review"), "medium", "answers are judged")
        self.assertEqual(models.effort(office, "des", {**self.task(task), "effort": "max"}, "answer"), "max")

        argv = launch.command_for(office, "rev", "engine", effort="xhigh")["argv"]
        self.assertEqual(argv[argv.index("--effort") + 1], "xhigh")
        argv = launch.command_for(office, "eng", "engine", effort="high")["argv"]
        self.assertEqual(argv[-3:], ["-c", "model_reasoning_effort=high", "-"])
        # What the roster says of one agent holds for it, whatever its task.
        self.ok("agent", "edit", "rev", "--option=--effort", "--option=low")
        argv = launch.command_for(self.office, "rev", "engine", effort="xhigh")["argv"]
        self.assertEqual([argv[at + 1] for at, part in enumerate(argv) if part == "--effort"], ["low"])
        self.ok("agent", "edit", "eng", "--option=-c", "--option=model_reasoning_effort=low")
        argv = launch.command_for(self.office, "eng", "engine", effort="xhigh")["argv"]
        self.assertEqual([part for part in argv if "reasoning_effort" in part], ["model_reasoning_effort=low"])

    def test_a_sessions_pythons_load_the_crews_site_hook(self) -> None:
        """Whatever the vendor: the same temporary folders for all of them (sandbox/sitecustomize.py)."""
        for agent in ("rev", "eng"):
            first = Path(launch.command_for(self.office, agent, "engine")["env"]["PYTHONPATH"].split(os.pathsep)[0])
            self.assertTrue((first / "sitecustomize.py").is_file(), first)
        with mock.patch.dict(os.environ, {"PYTHONPATH": "X:/own"}):
            path = launch.command_for(self.office, "eng", "engine")["env"]["PYTHONPATH"].split(os.pathsep)
        self.assertEqual(path[1:], ["X:/own"], "what the machine had set stays, after the hook")

    def test_a_sandboxed_session_reaches_the_gpu_lock(self) -> None:
        argv = launch.command_for(self.office, "eng", "engine")["argv"]
        folder = locks.gpu_dir(self.office)
        self.assertTrue(folder.is_dir())
        self.assertEqual(argv[argv.index(folder.as_posix()) - 1], "--add-dir")

    def test_a_sandboxed_session_reaches_the_shared_caches(self) -> None:
        """A first configure takes the shared shader store's publish lock (machine.json names it under
        `{root}/cache`): a reviewer's fresh worktree could not build when its sandbox stopped there."""
        argv = launch.command_for(self.office, "eng", "engine")["argv"]
        folder = self.office.root / "cache"
        self.assertTrue(folder.is_dir())
        self.assertEqual(argv[argv.index(folder.as_posix()) - 1], "--add-dir")

    def test_codex_runs_sandboxed_in_its_worktree(self) -> None:
        argv = launch.command_for(self.office, "eng", "engine")["argv"]
        self.assertEqual(argv[:2], ["codex", "exec"])
        self.assertEqual(argv[argv.index("-C") + 1], self.worktree("eng").as_posix())
        self.assertEqual(argv[argv.index("-s") + 1], "workspace-write")
        self.assertEqual(argv[-1], "-", "the prompt comes from stdin, after every option")
        self.assertNotIn("--settings", argv)
        argv = launch.command_for(self.office, "eng", "engine", model="some-model")["argv"]
        self.assertEqual(argv[-3:], ["-m", "some-model", "-"])

    def test_an_agent_carries_its_own_model_and_options(self) -> None:
        self.ok("agent", "add", "eng2", "--role", "engine", "--vendor", "codex", "--model", "small",
                "--option=-c", "--option=model_reasoning_effort=low")
        argv = launch.command_for(self.office, "eng2", "engine")["argv"]
        self.assertEqual(argv[argv.index("-m"):], ["-m", "small", "-c", "model_reasoning_effort=low", "-"])
        self.assertIn("model (what its task needs), options (none)", self.ok("agent", "edit", "eng2", "--model", "",
                                                                         "--option", ""))
        self.assertNotIn("-m", launch.command_for(self.office, "eng2", "engine")["argv"])
        self.assertIn("rev9: review on mock; it works in every repository",
                      self.ok("agent", "add", "rev9", "--role", "review", "--vendor", "mock"))

    def test_roles_that_fetch_references_get_the_network(self) -> None:
        self.ok("agent", "add", "mdl", "--role", "art-model", "--vendor", "codex")
        argv = launch.command_for(self.office, "mdl", "engine")["argv"]
        self.assertIn("sandbox_workspace_write.network_access=true", argv)
        self.assertNotIn("sandbox_workspace_write.network_access=true",
                         launch.command_for(self.office, "eng", "engine")["argv"])

    def test_gemini_takes_the_prompt_as_an_argument(self) -> None:
        self.ok("agent", "add", "gem", "--role", "design", "--vendor", "gemini")
        spec = launch.command_for(self.office, "gem", "engine")
        self.assertIsNone(spec["stdin"])
        prompt = spec["argv"][spec["argv"].index("-p") + 1]
        self.assertTrue(prompt.endswith(" next --agent gem"), "the command ends the prompt: nothing trails it")
        self.assertNotIn("\n", prompt)
        self.assertNotIn('"', prompt)
        self.assertIn("'.' is not a task's id", self.refused("next", ".", "--agent", "gem"))

    def test_a_dry_run_prints_the_prompt_and_the_command(self) -> None:
        self.new_task()
        text = self.ok("launch", "des", "--dry-run")
        self.assertIn("prompt: You are agent des", text)
        self.assertIn("mock_agent.py", text)
        self.assertIn("it would claim DES-1", text)
        self.assertEqual(self.task("DES-1")["status"], "ready", "a dry run claims nothing")

    def test_what_a_run_cost_is_read_from_its_output(self) -> None:
        spec = {"output": "claude-stream", "last": ""}
        steps = [{"type": "system", "subtype": "init", "session_id": "s1"},
                 *({"type": "assistant", "session_id": "s1", "message": {
                     "id": name, "content": [{"type": "text", "text": said}] if said else [{"type": "tool_use"}],
                     "usage": {"input_tokens": 1, "cache_read_input_tokens": read, "cache_creation_input_tokens": 9,
                               "output_tokens": 2}}}
                   for name, said, read in (("m1", "I begin.", 100), ("m1", "", 100), ("m2", "Now the film.", 290)))]
        stream = "noise\n" + "".join(json.dumps(event) + "\n" for event in steps)
        info = launch.summarize(spec, stream + json.dumps({
            "type": "result", "result": "done", "session_id": "s1", "total_cost_usd": 0.42, "is_error": False,
            "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 900,
                      "cache_creation_input_tokens": 90}}) + "\n")
        self.assertEqual((info["session"], info["costUsd"], info["error"], info["tail"]), ("s1", 0.42, False, "done"))
        # What a session read is its new input and what it read again from the cache: most of it, usually.
        self.assertEqual(info["tokens"], {"in": 1000, "cached": 900, "out": 5})
        # ENG-8, 2026-12-21: 96 M tokens of a session that was stopped were booked as none. What it had used is
        # in its messages, each counted once; the line it was stopped in is torn.
        info = launch.summarize(spec, stream + '{"type":"assistant","mess')
        self.assertEqual((info["tokens"], info["session"]), ({"in": 410, "cached": 390, "out": 4}, "s1"))
        self.assertEqual((info["costUsd"], info["tail"]), (None, "Now the film."))
        spec = {"output": "codex-jsonl", "last": str(self.base / "none.txt")}
        info = launch.summarize(spec, '{"type":"thread.started","thread_id":"t1"}\n'
                                      '{"type":"turn.completed","usage":{"input_tokens":7,"output_tokens":3}}\n'
                                      '{"type":"turn.completed","usage":{"input_tokens":50,"cached_input_tokens":40,'
                                      '"output_tokens":2}}\n')
        self.assertEqual((info["session"], info["tokens"]), ("t1", {"in": 57, "cached": 40, "out": 5}))
        self.assertEqual((info["error"], info["why"], info["tail"]), (None, "", ""))
        self.assertEqual(launch.summarize({"output": "claude-stream", "last": ""}, "not json")["tail"], "not json")
        self.assertIsNone(launch.summarize({"output": "claude-stream", "last": ""}, "not json")["tokens"])
        # A Codex session that was stopped never says what it used: its own record does, as a running total.
        folder = self.base / "codex" / "sessions" / "2026" / "12" / "22"
        lines = [{"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {
            "input_tokens": total, "cached_input_tokens": total - 10, "output_tokens": 3}}}} for total in (100, 700)]
        self.write("rollout-2026-12-22T10-00-00-t9.jsonl", "".join(json.dumps(line) + "\n" for line in lines)
                   + '{"type":"event_msg","payload":{"type":"agent_message"}}\n', folder)
        with mock.patch.dict(os.environ, {"CODEX_HOME": str(self.base / "codex")}):
            info = launch.summarize(spec, '{"type":"thread.started","thread_id":"t9"}\n{"type":"item')
            self.assertEqual(info["tokens"], {"in": 700, "cached": 690, "out": 3})
            self.assertIsNone(launch.summarize(spec, '{"type":"thread.started","thread_id":"t8"}\n')["tokens"])


class Refused(CrewCase):
    """2026-12-23: a command line two months old was refused the newest model, and the run said "no delivery"."""

    def test_the_vendors_reason_is_kept_apart_from_the_last_words(self) -> None:
        last = self.base / "last.txt"
        last.write_bytes(b"I will run the checks.")
        spec = {"output": "codex-jsonl", "last": str(last)}
        answer = json.dumps({"type": "error", "status": 400, "error": {"message": "The model is\nnot supported."}})
        for event in ({"type": "error", "message": answer}, {"type": "turn.failed", "error": {"message": answer}},
                      {"type": "error", "message": "The model is not supported."}):
            info = launch.summarize(spec, json.dumps(event) + "\n")
            self.assertEqual((info["error"], info["why"], info["tail"]),
                             (True, "The model is not supported.", "I will run the checks."))
        info = launch.summarize(spec, json.dumps({"type": "error", "message": "x" * 5000}) + "\n")
        self.assertLess(len(info["why"]), 320, "a service may answer with a page")
        info = launch.summarize(spec, '{"type":"error","message":"Reconnecting 1/5"}\n{"type":"turn.completed"}\n')
        self.assertEqual((info["error"], info["why"]), (None, ""), "it got over that")

        spec = {"output": "claude-stream", "last": ""}
        said = json.dumps({"type": "assistant", "message": {"id": "m", "content": [{"type": "text", "text": "Now"}]}})
        for final, why in (({"result": "API Error: 529"}, "API Error: 529"),
                           ({"errors": ["No such model", "x"]}, "No such model; x"),
                           ({"subtype": "error_max_turns"}, "error_max_turns")):
            info = launch.summarize(spec, f"{said}\n" + json.dumps({"type": "result", "is_error": True, **final}))
            self.assertEqual((info["error"], info["why"], info["tail"]), (True, why, "Now"))

    def test_a_session_its_vendor_refused_says_why(self) -> None:
        self.new_task()
        said = {"session": None, "costUsd": None, "tokens": None, "error": True, "why": "The model is not supported.",
                "tail": "I will run the checks."}
        with mock.patch.object(launch, "after_run", return_value=[]), \
                mock.patch.object(launch, "summarize", return_value=said):
            result = launch.launch(self.office, "des")
        self.assertEqual((result["outcome"], result["progress"]),
                         ("no delivery: The model is not supported.", False))

    def test_an_interrupted_launcher_ends_its_session(self) -> None:
        """Else it goes on in its worktree, and the next launch starts another beside it."""
        self.new_task(brief=SCRIPT.format(script=json.dumps({"rounds": [{"sleep": 120}]})))
        started, wait = [], launch.Command.wait

        def interrupted(process, timeout=None):
            started.append(process)
            if len(started) == 1:
                raise KeyboardInterrupt
            return wait(process, timeout)

        with mock.patch.object(launch.Command, "wait", interrupted), self.assertRaises(KeyboardInterrupt):
            launch.launch(self.office, "des")
        self.assertIsNotNone(started[0].poll(), "it has ended")


class MockTeam(CrewCase):
    def test_a_scripted_team_carries_a_task_into_the_integration_branch(self) -> None:
        script = json.dumps({"write": {"docs/design/note.md": "# Note\n\nWhat it is for.\n"}})
        task = self.new_task(brief=SCRIPT.format(script=script))
        result = launch.launch(self.office, "des")
        self.assertEqual(result["exit"], 0, result)
        self.assertEqual(self.task(task)["status"], "delivered", result["tail"])
        self.assertEqual(self.office.agent("des")["runs"], 1)
        result = launch.launch(self.office, "rev2")
        self.assertEqual(self.task(task)["status"], "approved", result["tail"])
        self.assertIn("merged", self.ok("merge"))
        self.assertEqual(git("show", "crew/main:docs/design/note.md", cwd=self.repo), "# Note\n\nWhat it is for.")
        self.assertIn("skipped", launch.launch(self.office, "des"), "no session is started for nothing")
        self.assertIn("nothing to do", self.ok("launch", "des"))
        kinds = [event["kind"] for event in self.office.events()]
        for kind in ("task.new", "task.claim", "task.deliver", "review.finish", "task.merge", "launch", "launch.end"):
            self.assertIn(kind, kinds)

    def test_scripted_findings_are_answered(self) -> None:
        script = json.dumps({"review": ["changes", "approve"],
                             "rounds": [{"write": {"docs/design/note.md": "# Note\n"}},
                                        {"write": {"docs/design/note.md": "# Note\n\nBetter.\n"}}]})
        task = self.new_task(brief=SCRIPT.format(script=script))
        launch.launch(self.office, "des")
        launch.launch(self.office, "rev2")
        self.assertEqual(self.task(task)["status"], "changes")
        launch.launch(self.office, "des")
        launch.launch(self.office, "rev2")
        self.assertEqual(self.task(task)["status"], "approved")
        self.assertEqual([r["verdict"] for r in self.task(task)["reviews"]], ["changes", "approve"])

    def test_a_scripted_agent_that_strays_is_stopped_by_the_gate(self) -> None:
        script = json.dumps({"write": {"docs/design/note.md": "# Note\n", "AGENTS.md": "# My own rules\n"}})
        task = self.new_task(brief=SCRIPT.format(script=script))
        result = launch.launch(self.office, "des")
        self.assertIn("AGENTS.md: outside the task's paths", result["tail"])
        self.assertEqual(self.task(task)["status"], "doing")

    def test_dispatch_starts_the_agents_that_have_work(self) -> None:
        self.ok("agent", "add", "des3", "--role", "design", "--vendor", "mock", "--auto")
        self.ok("agent", "add", "rev3", "--role", "review", "--vendor", "mock", "--auto")
        self.assertIn("no agent has work waiting", self.ok("dispatch"))
        task = self.new_task()
        self.assertIn("des3: would claim DES-1 in engine", self.ok("dispatch", "--dry-run"))
        self.assertIn("des3: exit 0", self.ok("dispatch"))
        self.assertEqual(self.task(task)["status"], "delivered")
        self.assertIn("rev3: exit 0", self.ok("dispatch"))
        self.assertEqual(self.task(task)["status"], "approved")


class HandIn(CrewCase):
    """A session does not wait for a build or a test run: it hands its delivery in, and the gate runs when
    the session has ended."""

    FAILS = "auto: {py} -c \"import sys; print('the check says no'); sys.exit(3)\" :: it fails"

    def test_a_session_hands_in_and_the_launcher_gates_and_delivers(self) -> None:
        task = self.new_task()
        result = launch.launch(self.office, "des")
        self.assertIn("DES-1 is handed in. End your session now", result["tail"])
        self.assertIn("DES-1: the gate passed, delivered at", result["settled"][0])
        done = self.task(task)
        self.assertEqual(done["status"], "delivered")
        self.assertIsNone(done["handIn"])
        self.assertIsNone(done["snapshot"], "the launcher commits outside any sandbox")
        self.assertEqual(done["head"], git("rev-parse", "task/DES-1", cwd=self.repo))
        self.assertEqual(self.commit_message("task/DES-1"), "DES-1: Write the note")
        self.assertEqual(git("status", "--porcelain", cwd=self.worktree("des")), "")
        kinds = [event["kind"] for event in self.office.events()]
        self.assertLess(kinds.index("task.handin"), kinds.index("task.deliver"))
        self.assertLess(kinds.index("task.deliver"), kinds.index("launch.end"), "settled within the run")
        self.assertIn("review DES-1", self.ok("next", "--agent", "rev"))

    def test_a_gate_that_fails_after_the_session_leaves_the_task_with_its_author(self) -> None:
        task = self.new_task(accept=(self.FAILS,))
        result = launch.launch(self.office, "des")
        self.assertIn("is handed in", result["tail"], "the quick checks passed")
        self.assertIn("DES-1: the gate failed (A1 it fails); it stays with des", result["settled"][0])
        left = self.task(task)
        self.assertEqual((left["status"], left["assignee"], left["handIn"]), ("doing", "des", None))
        self.assertIn("the gate after the session failed: A1 it fails", left["note"])
        self.assertIn("task.gate.failed", [event["kind"] for event in self.office.events()])
        self.assertEqual(git("status", "--porcelain", cwd=self.worktree("des")), "", "the work is committed")
        brief = self.ok("next", "--agent", "des")
        self.assertIn("did not pass the gate that ran after your session", brief)
        self.assertIn("the check says no", brief, "what failed is in the message, not only a path to it")
        self.assertIn("Now: nothing", self.ok("next", "--agent", "rev"))

    def test_the_quick_checks_refuse_at_once(self) -> None:
        script = json.dumps({"write": {"docs/design/note.md": "# Note\n", "AGENTS.md": "# My own rules\n"}})
        task = self.new_task(brief=SCRIPT.format(script=script))
        result = launch.launch(self.office, "des")
        self.assertIn("FAIL: not handed in", result["tail"])
        self.assertEqual(result["settled"], [])
        self.assertIsNone(self.task(task).get("handIn"))

    def test_a_hand_in_left_behind_is_gated_before_the_next_session(self) -> None:
        task = self.new_task()
        with mock.patch.object(launch, "after_run", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):  # the launcher was stopped right there
            launch.launch(self.office, "des")
        left = self.task(task)
        self.assertEqual(left["status"], "doing")
        self.assertIsNotNone(left["handIn"])
        self.assertGreater(left["cost"]["seconds"], 0, "what the session took is booked all the same")
        result = launch.launch(self.office, "des")
        self.assertEqual(self.task(task)["status"], "delivered")
        self.assertIn("DES-1: the gate passed", result["settled"][0])
        self.assertIn("skipped", result, "no session is spent on a task that only waited for its gate")
        self.assertEqual(self.office.agent("des")["runs"], 1)

    def test_a_gate_that_breaks_down_does_not_hide_its_session(self) -> None:
        task = self.new_task()
        with mock.patch.object(launch, "after_run", side_effect=PermissionError("a scanner holds it")):
            result = launch.launch(self.office, "des")
        self.assertEqual(result["exit"], 0, "a run counts it")
        self.assertEqual(result["settled"], ["what it left is not settled yet: PermissionError: a scanner holds it"])
        self.assertEqual((result["outcome"], result["progress"]), ("no delivery", False))
        self.assertIsNotNone(self.task(task)["handIn"], "the next launch gates it")

    def in_a_session(self):
        return mock.patch.dict(os.environ, {"AIR_CREW_SESSION": "des"})

    def test_a_session_is_told_to_hand_in_and_end(self) -> None:
        self.new_task()
        outside = self.ok("next", "--agent", "des")
        self.assertIn("commits, runs the gate and hands the task to review", outside)
        with self.in_a_session():
            inside = self.ok("next", "--agent", "des")
        self.assertIn("Hand in and end your session", inside)
        self.assertNotIn("commits, runs the gate and hands the task to review", inside)

    def test_now_runs_the_whole_gate_inside_a_session(self) -> None:
        task = self.new_task(accept=(self.FAILS,))
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        with self.in_a_session():
            code, text = self.crew("deliver", "--agent", "des", "--report", self.report("des", task), "--now")
        self.assertEqual(code, 1)
        self.assertIn("FAIL: not delivered", text)
        self.assertIsNone(self.task(task).get("handIn"))

    def test_a_gate_that_passed_on_this_tree_delivers_at_once(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        with self.in_a_session():
            self.ok("gate", "--agent", "des")
            text = self.deliver("des", task)
        self.assertIn("not run again", text)
        self.assertEqual(self.task(task)["status"], "delivered")

    def test_another_agents_session_is_not_this_callers(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        with mock.patch.dict(os.environ, {"AIR_CREW_SESSION": "rev"}):
            self.assertIn("delivered at", self.deliver("des", task))


class WarmUp(CrewCase):
    """What a task's paths call for is built before its session starts: the build a session would wait for."""

    RULES = json.dumps({**ENGINE_RULES, "gates": {**ENGINE_RULES["gates"], "affected": [
        {"name": "pipeline", "paths": ["tools/pipeline/**"], "targets": ["pipeline_tool", "aircli"]},
        {"name": "samples", "paths": ["tools/samples/**"], "targets": ["samples"], "optional": True},
        *ENGINE_RULES["gates"]["affected"]]}}, indent=2) + "\n"

    def setUp(self) -> None:
        super().setUp()
        self.builds: list[tuple[str, list[str]]] = []
        self.build_ok = True

        def build(office, worktree, agent, targets, config="Release", wait=7200.0, repo=None):
            sessions = sum(event["kind"] == "launch" for event in office.events())
            self.builds.append((f"{agent} after {sessions} session(s)", list(targets)))
            return buildtools.step("build " + " ".join(targets), self.build_ok, 12.0,
                                   "" if self.build_ok else "error C2065: 'x': undeclared identifier")

        for name, stand_in in (("build", build), ("configure", lambda *a, **k: buildtools.step("configure", True))):
            patcher = mock.patch.object(buildtools, name, stand_in)
            patcher.start()
            self.addCleanup(patcher.stop)

    def pipeline_task(self) -> str:
        return self.new_task(role="tools", title="A step of the pipeline", paths=("tools/pipeline/**",))

    def test_a_tasks_targets_are_built_before_its_session(self) -> None:
        task = self.pipeline_task()
        result = launch.launch(self.office, "tool")
        self.assertEqual(self.builds[0], ("tool after 0 session(s)", ["pipeline_tool", "aircli"]))
        self.assertEqual(result["settled"][0], "TOOL-1: built pipeline_tool aircli before the session (12 s)")
        kinds = [event["kind"] for event in self.office.events()]
        self.assertLess(kinds.index("launch.warmup"), kinds.index("launch"))
        self.assertEqual(self.task(task)["warmedUp"]["targets"], ["pipeline_tool", "aircli"])
        self.assertEqual(self.task(task)["status"], "delivered", result["tail"])
        launch.launch(self.office, "rev2")
        self.assertEqual(self.task(task)["status"], "approved")
        self.assertEqual([who for who, _ in self.builds if who.startswith("rev2")], [], "a review builds nothing")

    def test_the_session_is_told_that_its_tree_is_built(self) -> None:
        task = self.pipeline_task()
        self.ok("next", "--agent", "tool")
        self.assertIn("built pipeline_tool aircli", launch.warm_up(self.office, "tool", self.task(task)))
        self.assertNotIn("Your tree is built", self.ok("brief", "--agent", "tool"))
        with mock.patch.dict(os.environ, {"AIR_CREW_SESSION": "tool"}):
            self.assertIn("Your tree is built: pipeline_tool aircli", self.ok("brief", "--agent", "tool"))

    def test_documents_and_optional_targets_build_nothing(self) -> None:
        self.new_task()
        self.new_task(role="tools", title="More samples", paths=("tools/samples/**",))
        launch.launch(self.office, "des")
        launch.launch(self.office, "tool")
        self.assertEqual(self.builds, [])
        self.assertNotIn("launch.warmup", [event["kind"] for event in self.office.events()])

    def test_a_build_that_fails_does_not_keep_the_session_from_starting(self) -> None:
        task = self.pipeline_task()
        self.build_ok = False
        result = launch.launch(self.office, "tool")
        self.assertIn("TOOL-1: the build before the session failed: error C2065", result["settled"][0])
        self.assertEqual(result["exit"], 0)
        self.assertFalse(self.task(task)["warmedUp"]["ok"])
        self.assertIn("is handed in", result["tail"], "the session ran")
        self.assertIn("TOOL-1: the gate failed (build pipeline_tool aircli)", result["settled"][1])


class BeforeTheSession(CrewCase):
    """What a sandbox that keeps `.git` read-only cannot do is done by the launcher, before the session."""

    def setUp(self) -> None:
        super().setUp()
        real = launch.command_for

        def idle(*args, **kwargs) -> dict:  # a session that does nothing: what is in place is the launcher's
            return {**real(*args, **kwargs), "argv": [sys.executable, "-c", "pass"], "stdin": None}

        patcher = mock.patch.object(launch, "command_for", idle)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_claim_and_the_branch_are_in_place(self) -> None:
        task = self.new_task()
        result = launch.launch(self.office, "des")
        self.assertEqual(result["exit"], 0, result)
        taken = self.task(task)
        self.assertEqual((taken["status"], taken["assignee"]), ("doing", "des"))
        self.assertEqual(git("rev-parse", "--abbrev-ref", "HEAD", cwd=self.worktree("des")), "task/DES-1")
        self.assertIn('## Now: DES-1 "Write the note" (in hand)', self.ok("next", "--agent", "des"))

    def test_mail_waits_for_the_session(self) -> None:
        self.new_task()
        self.ok("say", "--agent", "rev", "--to", "des", "The note needs a title.")
        launch.launch(self.office, "des")
        self.assertIn("The note needs a title.", self.ok("next", "--agent", "des"))

    def test_a_worktree_that_cannot_follow_starts_no_session(self) -> None:
        gitops.ensure_worktree(self.office, "des", self.office.repo("engine"))
        self.write("docs/design/stray.md", "# Left behind\n", self.worktree("des"))
        task = self.new_task()
        result = launch.launch(self.office, "des")
        self.assertIn("could not take up DES-1", result["error"])
        self.assertIn("uncommitted changes (docs/design/stray.md)", result["error"])
        self.assertEqual((self.task(task)["status"], self.task(task)["assignee"]), ("ready", None))
        self.assertEqual(self.office.agent("des").get("runs", 0), 0)

    def merged_meanwhile(self, files: dict[str, str]) -> str:
        """Another task brings `files` into the integration branch; returns its head."""
        other = self.new_task(role="tools", title="Mend the pipeline", paths=("tools/**",))
        self.ok("next", "--agent", "tool")
        for name, text in files.items():
            self.write(name, text, self.worktree("tool"))
        self.deliver("tool", other)
        self.ok("next", "--agent", "rev2")
        self.review("rev2", other)
        self.ok("merge", other)
        return git("rev-parse", "crew/main", cwd=self.repo)

    def test_work_in_hand_follows_the_integration_branch(self) -> None:
        """A tool mended since the task began reaches the next session, with the work as it was."""
        task = self.new_task()
        self.ok("next", "--agent", "des")
        mine = self.worktree("des")
        self.write("docs/design/note.md", "# Half a note\n", mine)
        head = self.merged_meanwhile({"tools/pipeline.py": "print('mended')\n"})
        self.assertEqual((mine / "tools/pipeline.py").read_text(encoding="utf-8"), "print('pipeline')\n")
        self.assertEqual(self.ok("next", "--agent", "des").count("mended"), 0, "never inside a session")
        self.assertNotEqual(git("rev-parse", "HEAD", cwd=mine), head)

        self.assertEqual(launch.launch(self.office, "des")["exit"], 0)
        self.assertEqual(git("rev-parse", "HEAD", cwd=mine), head)
        self.assertEqual(git("rev-parse", "--abbrev-ref", "HEAD", cwd=mine), "task/DES-1")
        self.assertEqual((mine / "tools/pipeline.py").read_text(encoding="utf-8"), "print('mended')\n")
        self.assertEqual((mine / "docs/design/note.md").read_text(encoding="utf-8"), "# Half a note\n")
        self.assertEqual(self.task(task)["base"], head)
        caught = [e for e in self.office.events() if e["kind"] == "task.catchup"]
        self.assertEqual([(e["task"], e["how"], e["to"]) for e in caught], [(task, "fast-forward", head)])

        launch.launch(self.office, "des")
        self.assertEqual(len([e for e in self.office.events() if e["kind"] == "task.catchup"]), 1)

    def test_a_branch_with_commits_of_its_own_merges(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        mine = self.worktree("des")
        self.write("docs/design/note.md", "# A note\n", mine)
        git("add", "-A", cwd=mine)
        git("commit", "-q", "-m", "A note", cwd=mine)
        self.write("docs/design/more.md", "# More, not committed\n", mine)
        head = self.merged_meanwhile({"tools/pipeline.py": "print('mended')\n"})

        launch.launch(self.office, "des")
        self.assertEqual(git("merge-base", "HEAD", "crew/main", cwd=mine), head)
        self.assertEqual(git("log", "-1", "--format=%s", cwd=mine), "Bring task/DES-1 up to date with crew/main")
        self.assertEqual((mine / "tools/pipeline.py").read_text(encoding="utf-8"), "print('mended')\n")
        self.assertEqual((mine / "docs/design/more.md").read_text(encoding="utf-8"), "# More, not committed\n")
        self.assertEqual(self.task(task)["base"], head)
        self.assertEqual(git("diff", "--name-only", f"{head}..HEAD", cwd=mine), "docs/design/note.md")

    def test_a_branch_that_cannot_follow_stays_as_it_is(self) -> None:
        """A file in work that changed there too, or a conflict: nothing of the agent's is touched."""
        task = self.new_task()
        self.ok("next", "--agent", "des")
        mine = self.worktree("des")
        self.write("tools/pipeline.py", "print('mine, not committed')\n", mine)
        before = git("rev-parse", "HEAD", cwd=mine)
        self.merged_meanwhile({"tools/pipeline.py": "print('mended')\n"})

        self.assertEqual(launch.launch(self.office, "des")["exit"], 0, "the session starts all the same")
        self.assertEqual(git("rev-parse", "HEAD", cwd=mine), before)
        self.assertEqual((mine / "tools/pipeline.py").read_text(encoding="utf-8"), "print('mine, not committed')\n")
        event = [e for e in self.office.events() if e["kind"] == "task.catchup"][-1]
        self.assertEqual((event["task"], event["how"]), (task, "behind"))
        self.assertIn("files in work changed on crew/main too: tools/pipeline.py", event["why"])

        git("add", "-A", cwd=mine)
        git("commit", "-q", "-m", "Mine", cwd=mine)
        mine_committed = git("rev-parse", "HEAD", cwd=mine)
        launch.launch(self.office, "des")
        self.assertEqual(git("rev-parse", "HEAD", cwd=mine), mine_committed)
        self.assertEqual(git("status", "--porcelain", cwd=mine), "", "no merge left half done")
        event = [e for e in self.office.events() if e["kind"] == "task.catchup"][-1]
        self.assertEqual((event["how"], event["why"]), ("behind", "it conflicts with crew/main"))

    def test_a_review_that_was_not_given_returns_at_once(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.deliver("des", task)
        result = launch.launch(self.office, "rev2")
        self.assertEqual(result["settled"], ["DES-1: rev2 left without a review"])
        self.assertEqual(self.task(task)["reviewLeases"], {})
        self.assertEqual(git("rev-parse", "HEAD", cwd=self.worktree("rev2")), self.task(task)["head"],
                         "the reviewer's worktree was at the delivery")
        self.assertIn("review DES-1", self.ok("next", "--agent", "rev"))

    def test_a_review_left_by_a_launcher_that_died_is_given_back(self) -> None:
        task = self.delivered(risk="high")
        self.ok("next", "--agent", "rev2")
        self.ok("next", "--agent", "rev")
        self.review("rev", task, "changes")
        self.assertIn("Now: nothing", self.ok("next", "--agent", "des"), "rev2 holds a review nobody writes")
        result = launch.launch(self.office, "rev2")
        self.assertEqual(result["settled"], ["DES-1: rev2 left without a review"])
        self.assertIn("skipped", result, "the delivery has been returned: there is nothing to read")
        self.assertIn("answer the review", self.ok("next", "--agent", "des"))

    def test_what_the_work_builds_against_is_in_place(self) -> None:
        self.add_game()
        self.new_task(repo="game", paths=("design/**",))
        head = git("rev-parse", "crew/main", cwd=self.repo)
        self.assertFalse((self.root / "src" / "engine" / head[:12]).exists())
        launch.launch(self.office, "des")
        self.assertTrue((self.root / "src" / "engine" / head[:12] / "crew.json").is_file(),
                        "the engine's source at the commit the game builds against")


class Limits(CrewCase):
    """A session knows when it ends, and one that is stopped leaves its bill and its work behind."""

    def stopped(self, agent: str, *command: str) -> dict:
        real = launch.command_for

        def sleeping(*args, **kwargs) -> dict:
            says = json.dumps({"type": "assistant", "session_id": "s9", "message": {
                "id": "m1", "content": [{"type": "text", "text": "One more film."}],
                "usage": {"input_tokens": 5, "cache_read_input_tokens": 7_000_000, "output_tokens": 1}}})
            code = f"import subprocess, sys, time; print({says!r}, flush=True); " \
                   f"subprocess.run({list(command)!r}) if {bool(command)} else None; time.sleep(60)"
            return {**real(*args, **kwargs), "argv": [sys.executable, "-c", code], "stdin": None,
                    "output": "claude-stream"}

        with mock.patch.object(launch, "command_for", sleeping):
            return launch.launch(self.office, agent, timeout_minutes=0.25)  # what it does first takes seconds

    def test_a_session_that_is_stopped_is_paid_for_and_the_next_one_finds_its_work(self) -> None:
        """ENG-8, 2026-12-21: three hours of work, stopped while it filmed, and nothing said so."""
        task = self.new_task()
        writes = "import pathlib; pathlib.Path('docs/design/half.md').write_bytes(b'# Half\\n')"
        result = self.stopped("des", sys.executable, "-c", writes)
        self.assertTrue(result["timedOut"])
        self.assertEqual(result["outcome"], "stopped at its limit of 0 minutes, no delivery")
        self.assertEqual((result["tail"], result["progress"]), ("One more film.", False))
        left = self.task(task)
        self.assertEqual((left["status"], left["cost"]["in"]), ("doing", 7_000_005))
        packet = self.ok("next", "--agent", "des")
        self.assertIn("the last session was stopped at its limit", packet)
        self.assertIn("look at both first", packet)
        self.assertTrue((self.worktree("des") / "docs/design/half.md").is_file())

    def test_a_review_that_is_stopped_costs_its_task_too(self) -> None:
        task = self.delivered()
        result = self.stopped("rev2")
        self.assertEqual(result["outcome"], "stopped at its limit of 0 minutes, no verdict")
        self.assertEqual(result["settled"], ["DES-1: rev2 left without a review"])
        done = self.task(task)
        self.assertEqual((done["cost"]["reviews"]["in"], done["note"]), (7_000_005, ""))

    def test_a_lease_outlasts_a_session(self) -> None:
        """An agent at work is not taken for one that left: another would do the same, and its own result be refused."""
        lease, session = self.office.config["lease"], self.office.config["launch"]["timeoutMinutes"]
        self.assertGreater(lease["reviewMinutes"], session)
        self.assertGreater(lease["taskMinutes"], session)

    def test_a_session_is_told_when_it_ends(self) -> None:
        self.new_task()
        seen: dict = {}

        def ends_at_once(office, agent, *_) -> dict:
            seen["spec"] = real(office, agent, *_)
            return {**seen["spec"], "argv": [sys.executable, "-c", "pass"], "stdin": None}

        real = launch.command_for
        with mock.patch.object(launch, "command_for", ends_at_once):
            launch.launch(self.office, "des", timeout_minutes=90)
        with mock.patch.dict(os.environ, {"AIR_CREW_DEADLINE": seen["spec"]["env"]["AIR_CREW_DEADLINE"]}):
            packet = self.ok("next", "--agent", "des")
            self.assertRegex(packet, r"This session is stopped in (8\d|90) minutes \(at \d\d:\d\d\)")
            self.assertNotIn("NOTE: this session", self.ok("status"))
        with mock.patch.dict(os.environ, {"AIR_CREW_DEADLINE": store.later(12 * 60 + 30)}):
            self.assertIn("NOTE: this session is stopped in 12 minutes. Hand in now", self.ok("gate", "--static",
                                                                                              "--agent", "des"))
            self.assertIn("NOTE: this session", self.refused("excursion", "--agent", "des", "docs/x.md"))
        self.assertNotIn("is stopped in", self.ok("next", "--agent", "des"), "no launcher started this one")

    def test_two_reviewers_side_by_side_are_told_apart(self) -> None:
        task = self.delivered(risk="high")
        before = self.task(task)
        for agent in ("rev", "rev2"):
            self.ok("next", "--agent", agent)
        self.review("rev2", task)
        self.assertEqual(launch.outcome(self.office, "rev", task, "review", before), ("no verdict", False))
        self.assertEqual(launch.outcome(self.office, "rev2", task, "review", before), ("review 1: approve", True))


class Snapshot(CrewCase):
    def deliver_without_commit(self) -> str:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        with mock.patch.object(gitops, "commit_all", lambda *args, **kwargs: None):  # a read-only index
            text = self.deliver("des", task)
        self.assertIn("a snapshot commit is pending", text)
        return task

    def test_the_launcher_commits_what_a_sandboxed_agent_delivered(self) -> None:
        task = self.deliver_without_commit()
        pending = self.task(task)
        self.assertEqual(pending["snapshot"]["files"], ["docs/design/note.md"])
        self.assertIn("Now: nothing", self.ok("next", "--agent", "rev"), "nothing is reviewed before it is committed")
        self.assertIn("WAITS FOR A COMMIT: DES-1", self.ok("status"))
        notes = launch.after_run(self.office, "des")
        self.assertIn("DES-1: committed as", notes[0])
        done = self.task(task)
        self.assertIsNone(done["snapshot"])
        self.assertEqual(done["head"], git("rev-parse", "task/DES-1", cwd=self.repo))
        self.assertEqual(self.commit_message("task/DES-1"), "DES-1: Write the note")
        self.assertIn("review DES-1", self.ok("next", "--agent", "rev"))

    def test_a_tree_changed_after_its_gate_is_not_committed(self) -> None:
        task = self.deliver_without_commit()
        self.write("docs/design/note.md", "# Note, changed after the gate\n", self.worktree("des"))
        self.assertIn("changed after DES-1 passed its gate", self.refused("snapshot", task))
        notes = launch.after_run(self.office, "des")
        self.assertIn("snapshot refused", notes[0])
        self.assertEqual(self.task(task)["status"], "doing", "its agent delivers again")


class Guard(CrewCase):
    def test_edits_are_allowed_only_inside_the_task(self) -> None:
        office = self.office
        tree = self.worktree("des")
        ok, why = launch.guard(office, "des", str(tree / "docs/design/note.md"))
        self.assertFalse(ok)
        self.assertIn("you hold no task", why)
        self.new_task()
        self.ok("next", "--agent", "des")
        self.assertEqual(launch.guard(office, "des", str(tree / "docs/design/note.md")), (True, ""))
        self.assertEqual(launch.guard(office, "des", "docs/design/deep/er/note.md", cwd=tree), (True, ""))
        self.assertEqual(launch.guard(office, "des", str(self.root / "out" / "des" / "report.md")), (True, ""))
        ok, why = launch.guard(office, "des", str(tree / "AGENTS.md"))
        self.assertFalse(ok)
        self.assertIn("crew excursion AGENTS.md", why)
        ok, why = launch.guard(office, "des", str(self.root / "office" / "roster.json"))
        self.assertFalse(ok)
        self.assertIn("outside your worktrees", why)
        self.assertEqual(launch.guard(office, "des", str(tree / ".gitignore")), (True, ""), "a shared file")
        ok, why = launch.guard(office, "des", str(tree / "docs/design/builds/note.md"))
        self.assertFalse(ok)
        self.assertIn("docs/design/builds/note.md is ignored by git (.gitignore:1:build*/)", why)
        ok, why = launch.guard(office, "rev", str(self.worktree("rev") / "docs/design/note.md"))
        self.assertFalse(ok)
        self.assertIn("a reviewer changes nothing", why)

    def test_the_hook_refuses_with_exit_code_2(self) -> None:
        self.new_task()
        self.ok("next", "--agent", "des")
        tree = self.worktree("des")
        self.assertEqual(self.crew("guard", "--agent", "des", "--file", str(tree / "docs/design/a.md"))[0], 0)
        code, text = self.crew("guard", "--agent", "des", "--file", str(tree / "tools/x.py"))
        self.assertEqual(code, 2)
        self.assertIn("outside DES-1's paths", text)
        payload = json.dumps({"tool_name": "Write", "tool_input": {"file_path": str(tree / "tools/x.py")}})
        self.assertEqual(launch.guard_from_hook(self.office, "des", payload)[0], False)
        self.assertEqual(launch.guard_from_hook(self.office, "des", "not json"), (True, ""))


if __name__ == "__main__":
    unittest.main()
