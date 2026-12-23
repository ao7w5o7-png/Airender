"""A change read once by a session that had no part in it, outside the board (`crew read`)."""

from __future__ import annotations

import json
import os
import time
import unittest
from unittest import mock

from crewtest import CrewCase, git

from crew import buildtools, limits, reading  # noqa: E402

CODEX_SAYS = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 900, "output_tokens": 9}}) + "\n"
CLAUDE_SAYS = json.dumps({"type": "result", "result": "nothing found", "total_cost_usd": 0.05,
                          "usage": {"input_tokens": 5}}) + "\n"


class Reading(CrewCase):
    def setUp(self) -> None:
        super().setUp()
        self.asked: list[tuple[list[str], str]] = []
        self.environments: list[dict] = []
        for patcher in (mock.patch.object(reading.shutil, "which", lambda name: name),
                        mock.patch.object(reading.launch, "resolve", lambda name: name),
                        mock.patch.object(reading.buildtools, "run_logged", self.answer)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.code, self.said = 0, "src/A.cpp:3 - divides by zero - an empty list"
        environment = mock.patch.dict(os.environ)  # put back as it was
        environment.start()
        self.addCleanup(environment.stop)

    def answer(self, command, log, cwd, env=None, timeout=None, stall=None, given=None):
        self.asked.append((command, given.read_text(encoding="utf-8")))
        self.environments.append(env)
        if command[0] == "claude":
            return self.code, 61.0, CLAUDE_SAYS
        if self.said:
            with open(command[command.index("-o") + 1], "wb") as last:
                last.write(self.said.encode())
        return self.code, 61.0, CODEX_SAYS

    def called_by(self, name: str) -> None:
        """The session these tests run in has a vendor of its own: it does not count."""
        for other in ("CODEX_THREAD_ID", "CLAUDECODE"):
            os.environ.pop(other, None)
        os.environ[name] = "1"

    def spent(self, *vendors: str, used: float = 0.95) -> None:
        now = time.time()
        week = [{"name": "week", "minutes": limits.WEEK, "used": used, "resets": now + 3e5}]
        limits.keep(self.office, {vendor: week for vendor in vendors}, now)

    def test_what_is_not_committed_is_read_by_another_vendor_where_both_have_room(self) -> None:
        self.write("docs/design/one.md", "# One\n")
        self.write("docs/design/two.md", "# Two\n")
        git("add", "docs/design/one.md", cwd=self.repo)
        self.called_by("CLAUDECODE")
        text = self.ok("read", "--about", "Two notes, each with its title.")
        command, given = self.asked[0]
        self.assertEqual((command[0], command[command.index("-s") + 1]), ("codex", "read-only"))
        self.assertEqual(command[command.index("-m") + 1], self.office.config["models"]["vendors"]["codex"]["middle"])
        self.assertTrue(given.startswith(reading.ASKED))
        self.assertIn("in its maker's words (what was meant, not what is shown): Two notes, each with its title.",
                      given)
        self.assertIn("+# One", given)
        self.assertIn("+# Two", given, "a file git does not know yet is a part of the change")
        self.assertIn("src/A.cpp:3 - divides by zero", text)
        self.assertIn("tokens 900 in", text)
        self.assertEqual([event["vendor"] for event in self.office.events() if event["kind"] == "read"], ["codex"])

        self.called_by("CODEX_THREAD_ID")
        self.assertIn("nothing found", self.ok("read", "docs/design/one.md", "--difficulty", "hard"))
        command, given = self.asked[1]
        self.assertEqual((command[0], command[command.index("--model") + 1]), ("claude", "opus"))
        self.assertNotIn("# Two", given)
        self.assertNotIn("maker's words", given)
        os.chdir(self.repo / "docs" / "design")
        self.ok("read", "two.md")
        self.assertIn("# Two", self.asked[2][1], "a path is meant from where the caller stands")
        self.assertNotIn("# One", self.asked[2][1])
        os.chdir(self.repo)
        self.assertEqual(command[command.index("--tools") + 1], "Read,Glob,Grep", "it can change nothing")

    def test_a_commit_or_a_branch_is_read_too(self) -> None:
        self.assertIn("nothing is uncommitted here", self.refused("read"))
        git("checkout", "-q", "-b", "side", cwd=self.repo)
        self.write("docs/design/one.md", "# One\n")
        git("add", ".", cwd=self.repo)
        git("commit", "-q", "-m", "Why it is there", cwd=self.repo)
        self.write("docs/design/two.md", "# Two\n")
        self.ok("read", "--commit", "HEAD")
        self.assertIn("the files here may have changed since", self.asked[-1][1])
        self.assertIn("Why it is there", self.asked[-1][1])
        self.assertNotIn("# Two", self.asked[-1][1])
        self.ok("read", "--base", "HEAD~1")
        self.assertIn("+# One", self.asked[-1][1])
        self.assertIn("+# Two", self.asked[-1][1])
        with mock.patch.object(reading, "LARGEST", 10):
            self.assertIn("too much for one reading", self.refused("read"))
        git("checkout", "-q", "-", cwd=self.repo)
        git("commit", "-q", "--allow-empty", "-m", "Beside it", cwd=self.repo)
        git("merge", "-q", "--no-ff", "-m", "Both", "side", cwd=self.repo)
        self.ok("read", "--commit", "HEAD")
        self.assertIn("+# One", self.asked[-1][1], "a merge is what it brings to its first parent")
        self.assertIn("what you named is empty", self.refused("read", "--commit", "HEAD~1"))

    def test_the_account_says_who_reads_and_the_reader_had_no_part_in_it(self) -> None:
        self.write("docs/design/one.md", "# One\n")
        self.called_by("CLAUDECODE")
        self.spent("codex", used=0.7)  # it runs low: the maker's own vendor has room
        self.ok("read")
        command = self.asked[-1][0]
        self.assertEqual(command[0], "claude")
        self.assertFalse({"--continue", "-c", "--resume", "-r", "--fork-session"} & set(command), "a new session")
        self.assertEqual(self.environments[-1]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1",
                         "what the maker's sessions noted for themselves is not the reader's to know")
        self.ok("read", "--vendor", "codex")
        command = self.asked[-1][0]
        self.assertEqual(command[:2], ["codex", "exec"])
        self.assertIn("features.memories=false", command)

        self.spent("codex")
        self.assertIn("no model of codex is free to read it", self.refused("read", "--vendor", "codex"))
        self.spent("codex", "claude")
        self.assertIn("no model of any account is free to read it", self.refused("read"))

    def test_a_reader_that_fails_says_why(self) -> None:
        self.write("docs/design/one.md", "# One\n")
        self.said = ""
        self.assertIn("it gave no reading: exit 0, and no answer", self.refused("read", "--vendor", "codex"))
        self.code = buildtools.TIMED_OUT
        self.assertIn("stopped after 15 minutes", self.refused("read", "--vendor", "codex"))


if __name__ == "__main__":
    unittest.main()
