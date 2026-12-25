"""The crew's board through its command line: a task's life, and what the board refuses."""

from __future__ import annotations

import html
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from crewtest import CrewCase, git, remove_tree

from crew import board, dashboard, store  # noqa: E402


class Deliveries(unittest.TestCase):
    def test_a_review_judged_the_delivery_it_counted_and_old_records_go_by_time(self) -> None:
        task = {"deliveries": 2, "deliveredAt": "2026-12-20T01:26:58+08:00"}
        self.assertTrue(board.judged_this_delivery(task, {"delivery": 2, "at": "2026-12-20T01:26:58+08:00"}))
        self.assertFalse(board.judged_this_delivery(task, {"delivery": 1, "at": "2026-12-20T01:26:58+08:00"}))
        # ENG-4's records, from before the count: review 6 came 13 minutes before the delivery it did not see.
        old = {"deliveredAt": "2026-12-20T01:26:58+08:00"}
        self.assertFalse(board.judged_this_delivery(old, {"at": "2026-12-20T01:13:56+08:00"}))
        self.assertTrue(board.judged_this_delivery(old, {"at": "2026-12-20T01:29:35+08:00"}))


class Lifecycle(CrewCase):
    def test_a_task_goes_from_the_board_into_the_integration_branch(self) -> None:
        start = git("rev-parse", "main", cwd=self.repo)
        task = self.new_task(brief="Write docs/design/note.md: one paragraph on what the note is for.")
        self.assertEqual(task, "DES-1")

        packet = self.ok("next", "--agent", "des")
        self.assertIn('DES-1 "Write the note" (new)', packet)
        self.assertIn("You may change: docs/design/**", packet)
        self.assertIn("A role card of the test repository", packet)
        self.assertEqual(git("rev-parse", "--abbrev-ref", "HEAD", cwd=self.worktree("des")), "task/DES-1")
        self.assertEqual(self.task(task)["status"], "doing")

        self.write("docs/design/note.md", "# Note\n\nWhat it is for.\n", self.worktree("des"))
        self.assertIn("PASS", self.ok("gate", "--agent", "des"))
        self.assertIn("DES-1 delivered", self.deliver("des", task))
        delivered = self.task(task)
        self.assertEqual(delivered["status"], "delivered")
        self.assertEqual(delivered["head"], git("rev-parse", "task/DES-1", cwd=self.repo))
        self.assertEqual(self.commit_message("task/DES-1"), "DES-1: Write the note")

        packet = self.ok("next", "--agent", "rev")
        self.assertIn("review DES-1", packet)
        self.assertIn("The author's report", packet)
        self.assertIn("docs/design/note.md", packet)
        self.assertEqual(git("rev-parse", "HEAD", cwd=self.worktree("rev")), delivered["head"])
        self.review("rev", task)
        self.assertEqual(self.task(task)["status"], "approved")

        self.assertIn("DES-1: merged", self.ok("merge"))
        self.assertEqual(self.task(task)["status"], "merged")
        self.assertEqual(self.commit_message("crew/main"), "Merge DES-1: Write the note")
        self.assertEqual(git("show", "crew/main:docs/design/note.md", cwd=self.repo), "# Note\n\nWhat it is for.")
        self.assertEqual(git("rev-parse", "main", cwd=self.repo), start, "a protected branch moved")
        self.assertIn("nothing", self.ok("next", "--agent", "des").lower())

    def test_a_report_answers_every_criterion(self) -> None:
        task = self.new_task(accept=("the note exists", "the note names its reader"))
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        report = self.write("r.md", "# Report\n\nBuilt the note and read it again.\n\nA1: met - it exists\n",
                            self.root / "out" / "des")
        text = self.refused("deliver", "--agent", "des", "--report", report)
        self.assertIn("A2: no line", text)
        self.assertEqual(self.task(task)["status"], "doing")
        self.assertIn("delivered", self.deliver("des", task))

    def test_nobody_reviews_their_own_work_or_the_same_delivery_twice(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.deliver("des", task)
        path = self.write("x.md", "Looked at it and it is fine, every line of it.\n" + self.dimensions(),
                          self.root / "out" / "des")
        self.assertIn("nobody reviews their own work",
                      self.refused("review", "--agent", "des", task, "--verdict", "approve", "--file", path))
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        path = self.write("y.md", "Looked at it again and it is still fine as before.\n" + self.dimensions(),
                          self.root / "out" / "rev")
        self.refused("review", "--agent", "rev", task, "--verdict", "approve", "--file", path)

    def test_a_directors_decision_joins_the_brief_both_sides_read(self) -> None:
        """ENG-4, 2026-12-20: the director accepted a residual three times by mail; each new reviewer, who reads
        the brief and not the author's mail, raised it again."""
        task = self.new_task(brief="Write the note.")
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.deliver("des", task)
        text = "A1 is met by a one-line note: its title names the reader, which is all this note needs."
        self.refused("decide", "--agent", "rev", task, text)
        self.refused("decide", "--agent", "director", task, "fine")  # a decision says what and why
        self.ok("decide", "--agent", "director", task, text)
        brief = board.brief_of(self.office, task)
        self.assertTrue(brief.startswith("Write the note."), brief)
        self.assertIn("## The director's decisions", brief)
        self.assertIn(text, brief)
        self.assertEqual(self.task(task)["rulings"][0]["text"], text)
        self.assertIn(text, self.ok("next", "--agent", "rev"))
        self.assertIn(text, self.ok("inbox", "--agent", "des"))
        later = "A1 also holds for a note whose title is a question, since the question names the reader."
        self.ok("decide", "--agent", "director", task, later)
        self.assertEqual(board.brief_of(self.office, task).count("## The director's decisions"), 1)
        # The task's `decisions` are the crew's decision documents it has read: a ruling is not one of them
        # (ENG-4's author could not get its packet when they shared the name).
        self.assertTrue(all(isinstance(name, str) for name in self.task(task)["decisions"]))
        self.review("rev", task, "changes")
        self.assertIn(later, self.ok("next", "--agent", "des"))

    def test_a_person_judges_what_only_a_person_can(self) -> None:
        task = self.new_task(accept=("the note exists", "human: the note reads well"))
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.deliver("des", task)
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        self.assertIn("a person has yet to judge A2", self.refused("merge", task))
        self.assertIn("NEEDS A PERSON: DES-1 A2", self.ok("status"))
        self.ok("verdict", task, "A2", "--accept", "--note", "reads well")
        self.assertIn("merged", self.ok("merge", task))

    def test_a_verdict_is_on_the_words_it_was_given_for(self) -> None:
        """The criteria may change between two sessions, and a delivery be settled after that: what a person
        accepted under the same number before is no answer to the new words."""
        task = self.new_task(accept=("human: the note reads well", "human: the title is short"))
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.deliver("des", task)
        for criterion in ("A1", "A2"):
            self.ok("verdict", task, criterion, "--accept", "--note", "yes")
        self.ok("next", "--agent", "rev")
        self.review("rev", task, "changes")
        self.ok("task", "edit", task, "--accept", "human: the note reads well", "human: the title names the folder")
        self.ok("settle", task, "--note", "the first line may stay as it is")
        self.assertIn("a person has yet to judge A2", self.refused("merge", task))
        self.ok("verdict", task, "A2", "--accept", "--note", "it does")
        self.assertIn("merged", self.ok("merge", task))

    def test_a_rejected_look_returns_the_task(self) -> None:
        task = self.new_task(accept=("human: the note reads well",))
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.deliver("des", task)
        self.ok("verdict", task, "A1", "--reject", "--note", "too dry")
        self.assertEqual(self.task(task)["status"], "changes")
        self.assertIn("A1 rejected: too dry", self.ok("next", "--agent", "des"))


class Reviews(CrewCase):
    """What a review finds has a weight, the whole change is read once by as many as its risk asks for, and a
    delivery that answers findings is judged by its answers."""

    def test_findings_return_to_the_author_and_the_next_review_judges_the_answers(self) -> None:
        task = self.delivered()
        whole = self.ok("next", "--agent", "rev")
        self.assertIn("The whole change: `git diff", whole)
        self.assertIn("Judge it in every dimension", whole)
        self.review("rev", task, "changes")
        self.assertEqual(self.task(task)["status"], "changes")
        self.assertIn("nothing to merge", self.ok("merge"))

        packet = self.ok("next", "--agent", "des")
        self.assertIn("answer the review", packet)
        self.assertIn("**R1.F1** (review 1 by rev):\nF1: docs/design/note.md:1: the first line is wrong", packet)
        self.assertIn("`R1.F1: fixed - how`", packet)
        first = self.task(task)["head"]
        self.write("docs/design/note.md", "# Note\n\nWhat it is for.\n", self.worktree("des"))
        self.deliver("des", task)
        self.assertNotEqual(self.task(task)["head"], first)
        self.assertTrue((self.office.task_dir(task) / "report-1.md").exists(), "the first report is kept")

        packet = self.ok("next", "--agent", "rev")
        self.assertIn(f'review {task} "Write the note": the answers of its author', packet)
        self.assertIn("F1: docs/design/note.md:1: the first line is wrong", packet)
        self.assertIn(f"`git diff {first[:10]} {self.task(task)['head'][:10]} -- docs/design/note.md`", packet)
        self.assertIn("The whole change has been read (rev)", packet)
        self.assertNotIn("Judge it in", packet, "the dimensions were judged with the whole change")
        # An answer that is not judged is not a review, and one that is still wrong is no approval.
        short = "Looked at the new first line of the note, and it is better than it was before.\n"
        text = self.refused("review", "--agent", "rev", task, "--verdict", "approve", "--file",
                            self.review_file("rev", task, short))
        self.assertIn("R1.F1: no line `R1.F1: settled - what you checked`", text)
        text = self.refused("review", "--agent", "rev", task, "--verdict", "approve", "--file",
                            self.review_file("rev", task, short + "R1.F1: open - it still says nothing.\n"))
        self.assertIn("R1.F1: a finding and the verdict approve do not go together", text)
        self.ok("review", "--agent", "rev", task, "--verdict", "approve", "--file",
                self.review_file("rev", task, short + "**R1.F1**: settled - it names the reader now.\n"))
        self.assertEqual(self.task(task)["status"], "approved")
        self.ok("merge")
        self.assertEqual(self.task(task)["status"], "merged")

    def test_a_note_returns_nothing(self) -> None:
        """TOOL-17, 2026-12-21: a third return, a session and a review of it, for a case no real data meets."""
        task = self.delivered()
        self.ok("next", "--agent", "rev")
        only = self.review_text(task, notes=("docs/design/note.md:1: a second line would be kinder.",))
        text = self.refused("review", "--agent", "rev", task, "--verdict", "changes", "--file",
                            self.review_file("rev", task, only))
        self.assertIn("Notes alone (N1, ...) return nothing", text)
        text = self.refused("review", "--agent", "rev", task, "--verdict", "approve", "--file",
                            self.review_file("rev", task, only + "F1: docs/design/note.md:1: it is wrong.\n"))
        self.assertIn("F1: a finding and the verdict approve do not go together", text)
        self.ok("review", "--agent", "rev", task, "--verdict", "approve", "--file",
                self.review_file("rev", task, only))
        self.assertEqual(self.task(task)["status"], "approved")
        self.assertIn("review 1: approve by rev (claude)", self.ok("task", "show", task))
        self.assertIn("1 note(s)", self.ok("task", "show", task))
        self.ok("merge", task)
        told = self.ok("inbox", "--agent", "director")
        self.assertIn("Its reviews noted, and nothing was done about it: R1.N1 docs/design/note.md:1: a second line",
                      told)

    def test_two_reviewers_read_a_high_risk_change_side_by_side(self) -> None:
        task = self.delivered(risk="high")
        for agent in ("rev", "rev2"):
            self.assertIn("The whole change: `git diff", self.ok("next", "--agent", agent))
        self.assertEqual(board.reviewing(self.task(task)), {"rev", "rev2"})
        self.ok("agent", "add", "rev3", "--role", "review", "--vendor", "mock")
        self.assertIn("Now: nothing", self.ok("next", "--agent", "rev3"), "two are enough")
        self.review("rev", task)
        self.assertEqual(self.task(task)["status"], "delivered")
        self.review("rev2", task)
        self.assertEqual(self.task(task)["status"], "approved")

    def test_the_director_says_how_many_read_a_change(self) -> None:
        task = self.delivered(readers=2)
        self.assertIn("readers 2", self.ok("task", "show", task))
        self.review("rev", task)
        self.assertEqual(self.task(task)["status"], "delivered", "one of two has read it")
        self.review("rev2", task)
        self.assertEqual(self.task(task)["status"], "approved")
        dear = self.new_task(title="Another note", risk="high")
        self.assertIn("readers 2", self.ok("task", "show", dear))
        self.ok("task", "edit", dear, "--readers", "1")
        self.assertIn("readers 1", self.ok("task", "show", dear))
        self.assertIn("invalid choice", self.refused("task", "edit", dear, "--readers", "9"))

    def test_the_author_hears_both_reviewers_at_once(self) -> None:
        task = self.delivered(risk="high")
        self.ok("next", "--agent", "rev")
        self.ok("next", "--agent", "rev2")
        self.review("rev", task, "changes")
        self.assertEqual(self.task(task)["status"], "changes")
        self.assertIn("Now: nothing", self.ok("next", "--agent", "des"), "another reviewer still reads")
        self.assertIn("rev2 has not finished reading it", self.refused("next", "--agent", "des", task))
        self.assertIn(f"review {task}", self.ok("next", "--agent", "rev2"), "its review in hand goes on")
        self.review("rev2", task, "changes")
        packet = self.ok("next", "--agent", "des")
        self.assertIn("**R1.F1** (review 1 by rev)", packet)
        self.assertIn("**R2.F1** (review 2 by rev2)", packet)
        self.assertEqual(board.returns(self.task(task)), 1, "one delivery was returned, by two")

    def test_a_reading_stands_when_the_other_reviewers_finding_is_mended(self) -> None:
        """ENG-7, 2026-12-21: nine reviews, since each mend of ten lines cost both reviewers the whole change."""
        task = self.delivered(risk="high")
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        self.ok("next", "--agent", "rev2")
        self.review("rev2", task, "changes")
        self.answer("des", task, {"docs/design/note.md": "# Note\n\nWhat it is for.\n"})
        packet = self.ok("next", "--agent", "rev2")
        self.assertIn("the answers of its author", packet)
        self.review("rev2", task)
        done = self.task(task)
        self.assertEqual(done["status"], "approved")
        self.assertEqual([(r["by"], r["scope"], r["delivery"]) for r in done["reviews"]],
                         [("rev", "full", 1), ("rev2", "full", 1), ("rev2", "answer", 2)])

    def test_who_raised_a_finding_judges_its_answer_first(self) -> None:
        self.ok("agent", "add", "rev3", "--role", "review", "--vendor", "mock")
        task = self.delivered()
        self.ok("next", "--agent", "rev2")
        self.review("rev2", task, "changes")
        self.answer("des", task)
        urgent = self.delivered({"docs/crew/contracts/note.md": "# Note\n"}, agent="tool", role="tools",
                                title="An urgent note", paths=("docs/crew/contracts/**",), priority=0)
        self.assertEqual([board.next_for(self.office, agent)[0]["id"] for agent in ("rev2", "rev3")], [task, urgent])
        # Another reviewer may judge it as well, where the first one has no session left.
        with self.office.change():
            board.review_start(self.office, "rev3", task)
        self.assertEqual(board.scope(self.office, self.task(task), "rev3"), "answer")
        self.assertIn("rev3 is reviewing it", board.reviewable(self.office, self.task(task), "rev2"))

    def test_a_delivery_answered_by_its_report_alone_is_reviewed_again(self) -> None:
        """ENG-4, 2026-12-20: a reviewer asked for evidence, the author answered it in the report at the same
        commit, and the reviewer who had asked could not review that delivery: one approval of two, stuck."""
        task = self.delivered(risk="high")
        self.ok("next", "--agent", "rev")
        self.review("rev", task, "changes")
        head = self.task(task)["head"]
        self.answer("des", task)
        self.assertEqual(self.task(task)["head"], head, "the same commit, a new report")
        self.assertIn("it needs another reader", board.reviewable(self.office, self.task(task), "rev"))
        packet = self.ok("next", "--agent", "rev2")
        self.assertIn("The whole change: `git diff", packet, "it needs a second reader")
        self.assertIn("### Findings this delivery answers", packet)
        self.review("rev2", task)
        self.assertEqual(self.task(task)["status"], "approved", "read by two, and what the first asked is settled")

        again = self.delivered({"docs/crew/contracts/note.md": "# Note\n"}, agent="tool", role="tools",
                               title="Another note", paths=("docs/crew/contracts/**",), risk="high")
        for agent in ("rev", "rev2"):
            self.ok("next", "--agent", agent)
            self.review(agent, again, "changes")
            self.answer("tool", again)
        self.assertEqual(list(board.open_findings(self.office, self.task(again))), ["R2.F1"])
        self.assertIn("its author answered in the report alone", self.ok("next", "--agent", "rev2"), "who asked judges")
        self.review("rev2", again)
        self.assertEqual(self.task(again)["status"], "approved")

    def test_a_finding_that_stays_open_returns_it_without_a_new_one(self) -> None:
        task = self.delivered()
        self.ok("next", "--agent", "rev")
        self.review("rev", task, "changes")
        self.answer("des", task)
        self.ok("next", "--agent", "rev")
        self.review("rev", task, "changes", still=("R1.F1",))
        self.assertEqual(self.task(task)["status"], "changes")
        self.assertEqual(list(board.open_findings(self.office, self.task(task))), ["R1.F1"])
        self.assertIn("**R1.F1** (review 1 by rev)", self.ok("next", "--agent", "des"))

    def test_the_director_takes_a_delivery_as_it_stands(self) -> None:
        task = self.delivered(brief="Write the note.")
        why = "The first line may stay: nobody but the crew reads this note, and it goes with the next cleanup."
        self.assertIn("nobody has reviewed", self.refused("settle", task, "--note", why))
        self.ok("next", "--agent", "rev")
        self.assertIn("rev is reading it", self.refused("settle", task, "--note", why))
        self.review("rev", task, "changes")
        self.assertIn("this needs director or integrator",
                      self.refused("settle", task, "--agent", "des", "--note", why))
        self.write("docs/design/later.md", "# An afterthought\n", self.worktree("des"))
        text = self.ok("settle", task, "--note", why)
        self.assertIn("accepted as it is: R1.F1", text)
        self.assertIn("holds 1 change(s) made after that delivery, which are no part of it: docs/design/later.md", text)
        done = self.task(task)
        self.assertEqual((done["status"], done["reviews"][-1]["scope"]), ("approved", "director"))
        self.assertEqual(board.open_findings(self.office, done), {})
        self.assertEqual(board.readers(done), {"rev"}, "the director is no reader")
        self.assertIn(why, board.brief_of(self.office, task))
        self.assertIn("accepted as delivered", self.ok("inbox", "--agent", "des"))
        self.assertIn("merged", self.ok("merge", task))

    def test_what_is_settled_is_what_was_judged(self) -> None:
        task = self.delivered()
        self.ok("next", "--agent", "rev")
        self.review("rev", task, "changes")
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n\nHalf an answer\n", self.worktree("des"))
        self.assertIn("is doing: a delivery is settled",
                      self.refused("settle", task, "--note", "good enough as it was delivered"))

    def test_reviews_of_before_findings_had_a_weight_are_read_as_they_were_meant(self) -> None:
        """The records the office held when this came (ENG-7, ENG-8, TOOL-17) go on without being rewritten."""
        task = self.delivered(risk="high")
        old = self.task(task)
        office = self.office
        reviews = office.task_dir(task) / "reviews"
        reviews.mkdir(exist_ok=True)
        (reviews / "1.md").write_text("## Findings\n\n### F1. **P2** the note lies\n\nIt says three.\n\n"
                                      "### F2. It is short\n\nOne line.\n\n## Checked\n\nAll.\n", encoding="utf-8")
        (reviews / "2.md").write_text("Everything is as the brief asks.\n", encoding="utf-8")
        first = {"n": 1, "by": "rev", "vendor": "claude", "verdict": "changes", "head": "0" * 40, "delivery": 1,
                 "at": old["deliveredAt"]}
        old.update(status="changes", reviews=[first], sessions=6, sessionsAllowed=8)
        del old["reviewLeases"]
        old["reviewLease"] = {"agent": "rev2", "until": "2026-12-20T01:26:58+08:00"}
        self.assertEqual({name: f["title"] for name, f in board.open_findings(office, old).items()},
                         {"R1.F1": "P2** the note lies", "R1.F2": "It is short"})
        self.assertEqual(board.passage((reviews / "1.md").read_text(encoding="utf-8"), "F1"),
                         "### F1. **P2** the note lies\n\nIt says three.")
        self.assertEqual(board.reviewing(old), set())
        self.assertEqual(board.since_looked(office, old)["sessions"], 2, "8 allowed, 4 of them its last share")
        old["reviews"].append({**first, "n": 2, "by": "rev2", "verdict": "approve"})
        self.assertEqual(board.open_findings(office, old), {}, "an approval judged everything")
        self.assertEqual(board.readers(old), {"rev", "rev2"})
        with office.change():
            board.save(office, old)
            board.unblock(office, "director", board.park(office, "director", task, "look at it")["id"], "go on")
        self.assertNotIn("sessionsAllowed", self.task(task))
        self.assertIsNone(board.stuck(office, self.task(task)))


class Bounds(CrewCase):
    """What a task may take before the director looks at it, and what is said before it starts."""

    def test_a_task_that_goes_round_or_costs_too_much_waits_for_the_director(self) -> None:
        task = self.delivered()
        for _ in range(2):
            self.ok("next", "--agent", "rev")
            self.review("rev", task, "changes")
            self.assertIsNone(board.stuck(self.office, self.task(task)))
            self.answer("des", task)
        self.ok("next", "--agent", "rev")
        self.review("rev", task, "changes")
        why = board.stuck(self.office, self.task(task))
        self.assertIn("reviews have returned it 3 times", why)
        self.assertIn("`settle` takes the delivery as it stands", why)
        with self.office.change():
            board.park(self.office, "launcher", task, why)
        self.ok("unblock", task, "--note", "the finding is real: mend it")
        self.assertIsNone(board.stuck(self.office, self.task(task)), "the director's answer is worth new tries")

        with self.office.change():
            board.add_cost(self.office, task, 60, {"in": 20_000_000, "cached": 19_000_000, "out": 1000}, 4.5)
            board.add_cost(self.office, task, 60, {"in": 9_000_000, "cached": 8_000_000, "out": 1000}, None, "review")
        self.assertIsNone(board.stuck(self.office, self.task(task)))
        with self.office.change():
            board.add_cost(self.office, task, 60, {"in": 1_000_000, "out": 10}, 0.5)
        self.assertIn("it has taken 30 M tokens, and 30 M is what a task of normal risk may take",
                      board.stuck(self.office, self.task(task)))
        self.assertEqual(self.task(task)["cost"]["reviews"]["in"], 9_000_000)
        table = self.ok("costs")
        self.assertRegex(table, rf"{task} +changes +normal +0 +0 +3 +30\.0 M +9\.0 M +2 k +\$5\.00  Write the note")
        self.assertIn("1 task(s): 30.0 M tokens in", table)

    def test_a_task_that_will_be_dear_is_told_so_before_it_starts(self) -> None:
        many = tuple(f"it holds in case {number}" for number in range(7))
        text = self.ok("task", "new", "--role", "design", "--title", "Everything", "--paths", "docs/design/**",
                       "--accept", *many, "--brief", "Write it. " * 700)
        self.assertIn("note: DES-1 is heavy: 7 criteria: more than 6 is usually two tasks", text)
        self.assertIn("note: DES-1 is heavy: a brief of 7 kB", text)
        plan = {"tasks": [{"key": "a", "role": "tools", "title": "A", "paths": ["tools/x.py"], "accept": list(many),
                           "effort": "max"}]}
        text = self.ok("plan", "apply", self.write("plan.json", json.dumps(plan), self.base))
        self.assertIn("note: TOOL-1 is heavy", text)
        self.assertEqual(self.task("TOOL-1")["effort"], "max")
        plan["tasks"][0]["effort"] = "enormous"
        self.assertIn("effort is one of low", self.refused("plan", "apply", self.write(
            "plan.json", json.dumps(plan), self.base)))

    def test_a_task_that_needs_a_third_decision_needs_another_brief(self) -> None:
        task = self.new_task()
        for number in (1, 2):
            self.assertNotIn("rewrite it", self.ok("decide", task, f"Decision {number}: the note may leave out the "
                                                   f"tides, which nobody asked about."))
        self.assertIn("note: 3 decisions on one task by now", self.ok(
            "decide", task, "Decision 3: the note may leave out the moon, which nobody asked about."))
        # What was decided stays with the task when its brief is said anew, unless the new brief says it itself.
        path = self.write("brief.md", "Write the note, without the sky.\n", self.base)
        self.assertIn("the 3 decision(s) taken on it stay below its new brief",
                      self.ok("task", "edit", task, "--brief-file", path))
        brief = board.brief_of(self.office, task)
        self.assertTrue(brief.startswith("Write the note, without the sky.\n\n## The director's decisions"), brief)
        self.assertIn("Decision 3: the note may leave out the moon", brief)
        path = self.write("brief.md", "Write it.\n\n## The director's decisions\n\n- No sky.\n", self.base)
        self.assertNotIn("stay below", self.ok("task", "edit", task, "--brief-file", path))
        self.assertNotIn("Decision 3", board.brief_of(self.office, task))


class Ownership(CrewCase):
    def test_a_change_outside_the_tasks_paths_fails_the_gate_until_declared(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.write("docs/crew/contracts/units.md", "# Units\n\nMetres and seconds.\n", self.worktree("des"))
        code, text = self.crew("deliver", "--agent", "des", "--report", self.report("des", task))
        self.assertEqual(code, 1)
        self.assertIn("docs/crew/contracts/units.md: outside the task's paths", text)
        self.assertEqual(self.task(task)["status"], "doing")

        self.ok("excursion", "--agent", "des", "docs/crew/contracts/units.md", "--why", "the note needs seconds")
        text = self.deliver("des", task)
        self.assertIn("excursion: docs/crew/contracts/units.md (the note needs seconds)", text)
        self.assertIn("Excursions to judge: docs/crew/contracts/units.md", self.ok("next", "--agent", "rev"))

    def test_an_excursion_that_was_not_needed_is_taken_back(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.assertIn("say why", self.refused("excursion", "--agent", "des", "docs/crew/contracts/units.md"))
        self.ok("excursion", "--agent", "des", "docs/crew/contracts/units.md", "--why", "the note needs seconds")
        self.assertIn("is no longer declared",
                      self.ok("excursion", "--agent", "des", "docs/crew/contracts/units.md", "--withdraw"))
        self.assertEqual(self.task(task)["excursions"], [])
        text = self.refused("excursion", "--agent", "des", "docs/crew/contracts/units.md", "--withdraw")
        self.assertIn("declares no excursion to docs/crew/contracts/units.md (declared: none)", text)
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.deliver("des", task)
        self.assertNotIn("Excursions to judge", self.ok("next", "--agent", "rev"))

    def test_how_a_task_is_judged_may_change_while_it_is_worked_on(self) -> None:
        task = self.new_task(strict=["picture"])
        self.ok("next", "--agent", "des")
        self.assertIn("where it works (`--paths`, `--deps`, `--reads`) only before it starts",
                      self.refused("task", "edit", task, "--paths", "docs/**"))
        self.ok("task", "edit", task, "--strict")  # the director's answer to a question: rounding is accepted
        self.assertEqual(self.task(task)["strict"], [])
        told = self.ok("inbox", "--agent", "des")
        self.assertIn("what this task keeps as it is changed: nothing by its gate", told)
        self.ok("task", "edit", task, "--strict", "memory", "--priority", "1")
        self.assertEqual((self.task(task)["strict"], self.task(task)["priority"]), (["memory"], 1))
        self.assertIn("what this task keeps as it is changed: memory", self.ok("inbox", "--agent", "des"))

    def test_what_a_task_asks_for_changes_between_two_sessions(self) -> None:
        """ENG-8, 2026-12-21: a brief that asked for too much could only grow, by eight decisions below it."""
        task = self.new_task(accept=("the note exists", "it is filmed from three sides"), brief="Write and film it.")
        self.ok("next", "--agent", "des")
        less = ("task", "edit", task, "--accept", "the note exists", "--effort", "low", "--brief-file",
                self.write("brief.md", "Write it.\n", self.base))
        session = store.FileLock(self.office.dir / "locks" / "agent-des.lock")
        self.assertTrue(session.acquire(0))
        try:
            self.assertIn("changes between two sessions of its agent", self.refused(*less))
        finally:
            session.release()
        self.ok(*less)
        now = self.task(task)
        self.assertEqual(([c["text"] for c in now["accept"]], now["effort"]), (["the note exists"], "low"))
        packet = self.ok("next", "--agent", "des")
        self.assertIn("what this task asks for has changed: read its brief anew", packet)
        self.assertNotIn("filmed", packet)
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.deliver("des", task)
        self.refused("task", "edit", task, "--accept", "something else")  # a reviewer reads it now

    def test_tasks_whose_paths_meet_do_not_run_together(self) -> None:
        first = self.new_task(title="Rules of the garden", paths=("docs/design/garden/**",))
        second = self.new_task(title="Everything in design", paths=("docs/design/**",))
        third = self.new_task(title="Rules of the sea", paths=("docs/design/sea/**",))
        self.assertIn(first, self.ok("next", "--agent", "des"))
        packet = self.ok("next", "--agent", "des2")
        self.assertIn(third, packet, "a task beside it starts; the one over it waits")
        self.assertEqual(self.task(second)["status"], "ready")
        text = self.refused("next", "--agent", "des2", second)
        self.assertIn("des2 is doing DES-3", text)

    def test_an_excursion_into_another_tasks_files_is_refused(self) -> None:
        self.new_task(title="Garden", paths=("docs/design/garden/**",))
        self.new_task(title="Sea", paths=("docs/design/sea/**",))
        self.ok("next", "--agent", "des")
        self.ok("next", "--agent", "des2")
        text = self.refused("excursion", "--agent", "des", "docs/design/sea/tides.md", "--why", "a link")
        self.assertIn("belongs to DES-2", text)

    def test_a_tasks_paths_stay_inside_its_roles_domain(self) -> None:
        text = self.refused("task", "new", "--role", "design", "--title", "Fix the renderer", "--paths",
                            "src/renderer/**", "--accept", "it renders")
        self.assertIn("outside the domain of role 'design'", text)

    def test_only_the_director_or_integrator_manage_tasks(self) -> None:
        text = self.refused("task", "new", "--agent", "des", "--role", "design", "--title", "More work",
                            "--paths", "docs/design/**", "--accept", "done")
        self.assertIn("this needs director or integrator", text)

    def test_shared_files_are_merged_or_sent_back_on_conflict(self) -> None:
        first = self.new_task(title="Garden", paths=("docs/design/garden/**",))
        second = self.new_task(title="Sea", paths=("docs/design/sea/**",))
        for agent, task, line in (("des", first, "garden/"), ("des2", second, "sea/")):
            self.ok("next", "--agent", agent)
            self.write(".gitignore", f"{line.rstrip('/')}.tmp\n", self.worktree(agent))
            self.write(f"docs/design/{line}a.md", "# A\n", self.worktree(agent))
            self.assertIn("shared file: .gitignore", self.deliver(agent, task))
            self.ok("next", "--agent", "rev")
            self.review("rev", task)
        code, text = self.crew("merge")
        self.assertEqual(code, 1)
        self.assertIn(f"{first}: merged", text)
        self.assertIn(f"{second}: sent back, conflicts with crew/main in .gitignore", text)
        self.assertEqual(self.task(second)["status"], "changes")
        self.assertEqual(git("status", "--porcelain", cwd=self.worktree("integrator")), "",
                         "a refused merge leaves nothing behind")
        self.assertIn("not merged: conflicts with crew/main", self.ok("next", "--agent", "des2"))


class Planning(CrewCase):
    def test_a_plan_makes_a_graph_and_dependencies_wait(self) -> None:
        plan = {"tasks": [
            {"key": "sea", "role": "design", "title": "Rules of the sea", "paths": ["docs/design/sea/**"],
             "accept": ["the rules exist"], "deps": ["garden"]},
            {"key": "garden", "role": "design", "title": "Rules of the garden", "paths": ["docs/design/garden/**"],
             "accept": ["the rules exist", {"kind": "human", "text": "they read well"}], "priority": 1},
        ]}
        path = self.write("plan.json", json.dumps(plan), self.base)
        self.assertIn("DES-2, DES-1", self.ok("plan", "apply", path))
        self.assertEqual(self.task("DES-2")["deps"], ["DES-1"])
        self.assertIn("DES-1", self.ok("next", "--agent", "des"))
        self.assertIn("Now: nothing", self.ok("next", "--agent", "des2"))
        self.assertIn("waits for DES-1", self.ok("status"))

    def test_a_plan_with_a_cycle_or_a_bad_task_creates_nothing(self) -> None:
        plan = {"tasks": [
            {"key": "a", "role": "design", "title": "A", "paths": ["docs/design/a/**"], "accept": ["x"]},
            {"key": "b", "role": "design", "title": "B", "paths": ["src/**"], "accept": ["x"]},
        ]}
        path = self.write("plan.json", json.dumps(plan), self.base)
        self.refused("plan", "apply", path)
        self.assertEqual(self.ok("task", "list").strip(), "")
        plan["tasks"][1].update(paths=["docs/design/b/**"], deps=["a"])
        plan["tasks"][0]["deps"] = ["b"]
        path = self.write("plan.json", json.dumps(plan), self.base)
        self.assertIn("cyclic", self.refused("plan", "apply", path))

    def test_a_blocked_task_waits_for_the_director(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.ok("block", "--agent", "des", "--need", "which garden is meant?")
        self.assertEqual(self.task(task)["status"], "blocked")
        self.assertIn("blocked: which garden is meant?", self.ok("inbox"))
        self.assertIn("Now: nothing", self.ok("next", "--agent", "des"))
        self.ok("unblock", task, "--note", "the north one")
        packet = self.ok("next", "--agent", "des")
        self.assertIn("Note: the north one", packet)
        self.assertEqual(self.task(task)["status"], "doing")

    def test_a_released_task_continues_with_its_branch(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Half a note\n", self.worktree("des"))
        self.ok("task", "release", task, "--note", "des ran out of budget")
        self.assertEqual(self.task(task)["status"], "ready")
        self.assertEqual(self.commit_message("task/DES-1"), "DES-1: work in progress when the task was released")
        packet = self.ok("next", "--agent", "des2")
        self.assertIn("continues des's work on branch task/DES-1", packet)
        self.assertEqual((self.worktree("des2") / "docs/design/note.md").read_text(encoding="utf-8"), "# Half a note\n")

    def test_who_takes_a_task_up_is_set_before_it_starts_and_handed_on_after(self) -> None:
        task = self.new_task()
        self.assertIn("unknown vendor 'nobody'", self.refused("task", "edit", task, "--vendors", "nobody"))
        self.ok("task", "edit", task, "--vendors", "codex")
        self.assertEqual(self.task(task)["vendors"], ["codex"])
        self.assertIn("Now: nothing", self.ok("next", "--agent", "des"))  # a mock agent: not for it
        self.ok("task", "edit", task, "--vendors")  # any vendor again
        self.assertIn(task, self.ok("next", "--agent", "des"))
        self.assertIn(f"crew task release {task} --vendors", self.refused("task", "edit", task, "--vendors", "codex"))
        self.assertIn("no agent of claude holds role design",
                      self.ok("task", "release", task, "--vendors", "claude"))

    def test_what_a_task_reads_is_pinned_and_changes_reach_its_agent(self) -> None:
        task = self.new_task(reads=("docs/crew/contracts/units.md",))
        self.ok("next", "--agent", "des")
        self.assertNotIn("CHANGED", self.ok("brief", "--agent", "des"))

        other = self.new_task(role="tools", title="Units in seconds", paths=("docs/crew/contracts/**",))
        self.ok("next", "--agent", "tool")
        self.write("docs/crew/contracts/units.md", "# Units\n\nMetres, seconds.\n", self.worktree("tool"))
        self.write("docs/crew/decisions/0001-seconds.md", "# Time is in seconds\n", self.worktree("tool"))
        self.deliver("tool", other)
        self.ok("next", "--agent", "rev")
        self.review("rev", other)
        self.ok("merge")

        packet = self.ok("brief", "--agent", "des")
        self.assertIn("CHANGED since you read it: docs/crew/contracts/units.md", packet)
        self.assertIn("NEW decision: 0001-seconds.md (`git show crew/main:docs/crew/decisions/0001-seconds.md`)",
                      packet)
        self.ok("ack", "--agent", "des")
        self.assertNotIn("CHANGED", self.ok("brief", "--agent", "des"))
        self.assertEqual(self.task(task)["status"], "doing")


class Queues(CrewCase):
    def test_a_batch_tasks_items_are_leased_one_agent_each(self) -> None:
        task = self.new_task(title="Rocks", paths=("docs/design/rocks/**",))
        self.assertIn("3 item(s) added", self.ok("items", "add", task, "rock_a", "rock_b", "rock_c"))
        self.assertEqual(self.ok("items", "next", task, "--agent", "des", "--count", "2").split(), ["rock_a", "rock_b"])
        self.assertEqual(self.ok("items", "next", task, "--agent", "des2").split(), ["rock_c"])
        self.assertIn("none left", self.ok("items", "next", task, "--agent", "rev"))
        self.refused("items", "done", task, "rock_a", "--agent", "des2")
        self.ok("items", "done", task, "rock_a", "--agent", "des")
        self.ok("items", "done", task, "rock_b", "--agent", "des", "--fail", "--note", "no reference photo")
        self.assertEqual(json.loads(self.ok("items", "status", task)), {"todo": 0, "doing": 1, "done": 1, "failed": 1})
        self.assertIn("1 item(s) back", self.ok("items", "retry", task))
        self.assertEqual(self.ok("items", "next", task, "--agent", "des").split(), ["rock_b"])

    def test_mail_is_read_once_and_questions_reach_the_director(self) -> None:
        self.ok("say", "--agent", "des", "--to", "role:review", "the garden note is long: start at section 2")
        self.assertIn("des: the garden note is long", self.ok("inbox", "--agent", "rev"))
        self.assertIn("no new mail", self.ok("inbox", "--agent", "rev"))
        self.assertIn("des: the garden note is long", self.ok("inbox", "--agent", "rev2", "--peek"))
        self.ok("ask", "--agent", "des", "is the garden tidal?")
        self.assertIn("QUESTIONS for the director: 1", self.ok("status"))
        self.assertIn("? ", self.ok("inbox"))
        self.refused("say", "--agent", "des", "--to", "nobody", "hello")

    def test_the_board_is_written_as_a_page(self) -> None:
        self.new_task()
        self.ok("next", "--agent", "des")
        page = Path(self.ok("board").strip()).read_text(encoding="utf-8")
        self.assertIn("DES-1", page)
        self.assertIn("<!DOCTYPE html>", page)


class Pages(unittest.TestCase):
    def test_a_brief_flows_and_its_commands_stay_as_they_are(self) -> None:
        brief = ("## Why\n\nThe shadow of a thing\nthat moves\nleaves rings.\n- an item that\n  goes on\n- another\n"
                 "1. a step\n\n    aircli render \\\n      --frames 3\nafter it\n```\nas\nit is\n```\nand\nthe end")
        self.assertEqual(dashboard.flowing(brief),
                         "## Why\n\nThe shadow of a thing that moves leaves rings.\n- an item that goes on\n- another\n"
                         "1. a step\n\n    aircli render \\\n      --frames 3\nafter it\n```\nas\nit is\n```\nand the end")


class Proposals(CrewCase):
    def test_an_agent_files_a_bug_and_the_director_decides(self) -> None:
        self.assertIn("needs its reproduction", self.refused(
            "propose", "--agent", "eng", "--kind", "bug", "--role", "design", "--title", "The note contradicts itself",
            "--paths", "docs/design/note.md", "--accept", "the two sections agree"))
        text = self.ok("propose", "--agent", "eng", "--kind", "bug", "--role", "design",
                       "--title", "The note contradicts itself", "--paths", "docs/design/note.md",
                       "--accept", "the two sections agree", "--brief", "At crew/main: section 1 says 3, section 2 says 4.")
        self.assertIn("DES-1 proposed in engine (a draft until the director makes it ready)", text)
        task = self.task("DES-1")
        self.assertEqual((task["status"], task["kind"], task["by"]), ("draft", "bug", "eng"))
        self.assertIn("Now: nothing", self.ok("next", "--agent", "des"), "a draft is nobody's work yet")
        self.assertIn("proposed DES-1 (bug, engine, for design)", self.ok("inbox", "--agent", "director"))
        self.assertIn("this needs director or integrator", self.refused("task", "ready", "DES-1", "--agent", "eng"))
        self.ok("task", "ready", "DES-1")
        self.assertIn('## Now: DES-1 "The note contradicts itself" (new)', self.ok("next", "--agent", "des"))

    def propose(self, title: str, *more, refused: bool = False) -> str:
        """What a person's own session files, from its checkout."""
        return (self.refused if refused else self.ok)(
            "propose", "--kind", "bug", "--role", "design", "--title", title, "--paths", "docs/design/note.md",
            "--accept", "the shadow has one edge", "--brief", "At main: `show note` draws rings, one edge expected.", *more)

    def test_evidence_lies_with_the_task_and_whoever_reads_it_is_told(self) -> None:
        picture = self.write("shots/rings.png", "a picture", self.base / "worktree")
        log = self.write("run.log", "what it said", self.base / "worktree")
        self.propose("Shadows leave rings", "--evidence", str(picture), str(log))
        kept = self.root / "office/tasks/DES-1/evidence"
        remove_tree(self.base / "worktree")  # the place it was found in goes long before anybody takes it up
        self.assertEqual((kept / "rings.png").read_text(), "a picture")
        named = f"{(kept / 'rings.png').as_posix()}, {(kept / 'run.log').as_posix()}"
        self.assertIn(f"evidence: {named}", self.ok("task", "show", "DES-1"))
        self.ok("task", "ready", "DES-1")
        self.assertIn(f"Evidence kept with the task (open the pictures): {named}", self.ok("next", "--agent", "des"))
        # More of it, at any time: the newer file of a name takes the place of the older one.
        newer = self.write("RINGS.png" if os.name == "nt" else "rings.png", "a sharper picture", self.base / "other")
        self.ok("task", "edit", "DES-1", "--evidence", str(newer))
        self.assertEqual((kept / "rings.png").read_text(), "a sharper picture")
        self.ok("task", "edit", "DES-1", "--evidence", str(kept / "run.log"))  # it is there already
        self.assertEqual(len(list(kept.iterdir())), 2)
        self.assertEqual((kept / "run.log").read_text(), "what it said")
        self.assertIn("new evidence for this task", self.ok("inbox", "--agent", "des"))
        self.write("docs/design/note.md", "# Note\n\nOne edge.\n", self.worktree("des"))
        self.deliver("des", "DES-1")
        self.assertIn(f"Evidence kept with the task (open the pictures): {named}", self.ok("next", "--agent", "rev"))
        self.review("rev", "DES-1")
        self.ok("merge", "DES-1")
        self.assertIn("DES-1 is merged", self.refused("task", "edit", "DES-1", "--evidence", str(newer)))

    def test_evidence_that_cannot_be_kept_files_nothing(self) -> None:
        one, two = (self.write("shot.png", "x", self.base / folder) for folder in ("a", "b"))
        self.assertIn("no such file", self.propose("Rings", "--evidence", str(self.base / "gone.png"), refused=True))
        self.assertIn("no such file", self.propose("Rings", "--evidence", str(one.parent), refused=True))
        self.assertIn("two files of evidence are called shot.png",
                      self.propose("Rings", "--evidence", str(one), str(two), refused=True))
        with mock.patch.object(board, "EVIDENCE_BYTES", 1 << 20):
            large = self.write("film.bin", "x" * (3 << 20), self.base)
            self.assertIn("3 MiB of evidence: a task keeps 1", self.propose("Rings", "--evidence", str(large), refused=True))
        self.assertEqual(board.all_tasks(self.office), [])

    def test_what_may_be_filed_already_is_named(self) -> None:
        self.assertNotIn("may be the same", self.propose("Shadows leave rings on the floor"))
        self.assertNotIn("may be the same", self.propose("The floor is too dark when it rains"))
        text = self.propose("Rings where shadows moved")
        self.assertIn("note: DES-1 (draft) may be the same: Shadows leave rings on the floor", text)
        self.assertNotIn("DES-2", text)
        text = self.propose("Shadows leave rings where they moved")
        self.assertLess(text.index("DES-1 (draft)"), text.index("DES-3 (draft)"), "the most alike first")
        self.ok("task", "cancel", "DES-1")
        self.assertNotIn("DES-1", self.propose("Shadows and their rings again"))

    def test_a_person_sees_drafts_on_the_page_with_what_shows_them(self) -> None:
        picture = self.write("rings <1>.png" if os.name != "nt" else "rings & 1.png", "a picture", self.base)
        self.propose("Shadows leave <rings>", "--evidence", str(picture))
        written = self.root / "office/board.html"
        page = written.read_text(encoding="utf-8")  # without anybody asking for it
        kept = self.root / "office/tasks/DES-1/evidence" / picture.name
        self.assertIn("<h2>draft · 1</h2>", page)
        self.assertIn("Shadows leave &lt;rings&gt;", page)
        self.assertIn("`show note` draws rings, one edge expected.", page)
        self.assertIn("A1 [review] the shadow has one edge", page)
        self.assertIn(f"<img src='{html.escape(kept.as_uri())}'", page)
        self.ok("task", "ready", "DES-1")
        self.assertIn("<h2>ready · 1</h2>", written.read_text(encoding="utf-8"))
        self.assertEqual(Path(self.ok("board").strip()), written)

    def test_a_session_outside_the_crew_did_it(self) -> None:
        self.propose("Shadows leave rings")
        waits = self.new_task(title="Another", paths=("docs/design/other.md",), deps=["DES-1"])
        self.write("docs/design/note.md", "# Note\n\nOne edge.\n")
        git("add", "-A", cwd=self.repo)
        git("commit", "-q", "-m", "Give shadows one edge", cwd=self.repo)
        commit = git("rev-parse", "main", cwd=self.repo)
        self.assertIn("nothing", self.ok("next", "--agent", "des").lower(), "it waits for the draft")
        self.assertIn("no commit of engine", self.refused("task", "done", "DES-1", "--commit", "0123abcd"))
        self.assertIn("give the commit's id", self.refused("task", "done", "DES-1", "--commit", "HEAD"))
        text = self.refused("task", "done", "DES-1", "--commit", commit[:10])
        self.assertIn(f"{commit[:10]} is not in crew/main yet", text)
        self.assertEqual(self.task("DES-1")["status"], "draft")
        git("merge", "-q", "--ff-only", "main", cwd=self.office.repo("engine").worktree)
        self.assertIn("DES-1 is merged", self.ok("task", "done", "DES-1", "--commit", commit, "--note", "a session's"))
        self.assertEqual((self.task("DES-1")["merged"], self.task("DES-1")["note"]), (commit, "a session's"))
        self.assertIn(f"merged: {commit[:10]}", self.ok("task", "show", "DES-1"))
        self.assertIn(f"Now: {waits} ", self.ok("next", "--agent", "des"))
        self.assertIn("only a draft or a ready task", self.refused("task", "done", waits, "--commit", commit))
        self.assertIn("this needs director or integrator",
                      self.refused("task", "done", waits, "--commit", commit, "--agent", "des"))


if __name__ == "__main__":
    unittest.main()
