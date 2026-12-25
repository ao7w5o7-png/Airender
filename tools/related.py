"""Which of a program's C++ tests a change calls for: `air.py check` and `air.py test --changed` run these alone.

    always           every quick test: the hundreds that take under a second are a minute of work together, and see
                     most of what breaks
    changed          a test whose own lines changed, or those of a helper it calls in its file
    related          of the slow ones, for each file that changed, those that speak most of its lines, as many as fit

How much a test speaks of a file's change is what a search engine asks (Okapi BM25): the changed lines are the question,
the tests' texts are what is searched, and a word that few tests use tells more than one they all do. It needs neither a
build nor a record of earlier runs, but it is a guess: every test runs in CI after a push, and with `air.py test`.

What it is worth (2026-12-25): 231 functions of the engine, drawn by lot, were made to return at once, one after the
other. The 840 tests, 1300 s of work, saw 202 of them; the quick ones alone, 60 s, saw 158, and with the related ones,
60 s more, 194.
"""

from __future__ import annotations

import math
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

QUICK_SECONDS = 1.0
RELATED_SECONDS = 60.0  # of work, for the slow tests of one changed file
ALL_SECONDS = 480.0  # for those of all of them
FAINT = 0.35  # of the best one's score: what speaks less of the change does not run, though there would be time
STEM_WEIGHT = 4  # the name of a changed file counts as often as a word in so many lines

TEST = re.compile(r"^(?:TEST|TEST_CASES)\(\s*(\w+)")
WORD = re.compile(r"[A-Za-z_]\w{2,}")
PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@ ?(.*)")
SOURCES = (".cpp", ".h", ".hpp", ".hlsl", ".hlsli")


def words(text: str) -> Counter[str]:
    """The words of a text, and the parts of those put together: `OceanCut` is `oceancut`, `ocean` and `cut`."""
    found: Counter[str] = Counter()
    for word, times in Counter(WORD.findall(text)).items():
        parts = {part.lower() for part in PART.findall(word) if len(part) > 2}
        for part in parts | {word.lower().strip("_")}:
            found[part] += times
    return found


@dataclass
class Change:
    """What a change holds: the lines of each file that is no test's source, those that went and those that came, and
    for every source as it is now the numbers of those that are new (where lines went, of the one that follows)."""
    text: dict[str, list[str]] = field(default_factory=dict)
    lines: dict[str, set[int]] = field(default_factory=dict)

    def of(self, files: list[str]) -> Change:
        """What it says of these files alone."""
        return Change({file: self.text[file] for file in files if file in self.text}, self.lines)

    def query(self, file: str) -> Counter[str]:
        """How much each word of a file's change counts: one that stands in many of its lines a little more than one
        that does once, and the file's name as much as several."""
        found: Counter[str] = Counter()
        for line in self.text[file]:
            found.update(set(words(line)))
        parts = file.rsplit(".", 1)[0].split("/")
        for word in words(" ".join(parts[-1:] if file.endswith(SOURCES) else parts[-2:])):  # golden/raytracing.txt
            found[word] += STEM_WEIGHT
        return found


def is_test(file: str) -> bool:
    return file.startswith("tests/") or "/tests/" in file


def read_diff(diff: str) -> Change:
    """A change out of `git diff --unified=0`. A test's source has no text: a test that changed runs anyway, and what it
    is about need not be what else changed."""
    change, file = Change(), ""
    for line in diff.splitlines():
        if line.startswith(("--- ", "+++ ")):
            if line[4:6] in ("a/", "b/"):
                file = line[6:]
                if file.endswith(SOURCES):
                    change.lines.setdefault(file, set())
                    if not is_test(file):
                        change.text.setdefault(file, [])
        elif not file.endswith(SOURCES):
            continue
        elif hunk := HUNK.match(line):
            start, count = int(hunk[1]), int(hunk[2] or 1)
            change.lines[file].update(range(start, start + max(count, 1)))
            if file in change.text:
                change.text[file].append(hunk[3])
        elif line[:1] in "+-" and file in change.text:
            change.text[file].append(line[1:])
    return change


def changed(root: Path, base: str) -> Change:
    """What the working tree changes against `base`, new files included."""
    def git(*arguments: str) -> str:
        return subprocess.run(["git", "-c", "core.quotepath=off", *arguments], cwd=root, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace").stdout

    change = read_diff(git("diff", "--unified=0", "--no-renames", "--no-color", "--no-ext-diff", "--src-prefix=a/",
                           "--dst-prefix=b/", base))
    fresh = git("ls-files", "--others", "--exclude-standard").splitlines()
    for file in fresh:
        if file.endswith(SOURCES):
            lines = (root / file).read_text(encoding="utf-8", errors="replace").splitlines()
            change.lines[file] = set(range(1, len(lines) + 1))
            if not is_test(file):
                change.text[file] = lines
    for file in [*git("diff", "--name-only", "--no-renames", base).splitlines(), *fresh]:
        if is_test(file) and not file.endswith(SOURCES):
            change.text[file] = []  # a golden, a play: the test that names it is about it
    return change


@dataclass
class Test:
    file: str
    text: str
    lines: set[int]


def pieces(text: str) -> list[tuple[int, int, str]]:
    """(first line, last line, name) of what a source defines at its left margin. The name of a test is the test's."""
    found, begun, lines = [], None, text.split("\n")
    for number, line in enumerate(lines, 1):
        if begun is None and re.match(r"(?!namespace|using)[A-Za-z_]", line):
            begun = number
        if begun is not None and (line.startswith("}")
                                  or line.endswith(";") and "{" not in "".join(lines[begun - 1: number])):
            head = " ".join(lines[begun - 1: number]).split("{", 1)[0]
            test = TEST.match(head)
            called = re.search(r"([\w:]+)\s*\(", head) or re.search(r"(?:struct|class|enum(?: class)?)\s+(\w+)", head) \
                or re.search(r"(\w+)\s*(?:=|;|$)", head)
            found.append((begun, number, "TEST " + test[1] if test else called[1].rsplit(":", 1)[-1] if called else ""))
            begun = None
    return found


def tests_in(file: str, text: str) -> dict[str, Test]:
    """Each test of a source with the helpers of its file that it calls, directly or through others."""
    lines, own, helpers = text.split("\n"), {}, {}
    for first, last, name in pieces(text):
        body = ("\n".join(lines[first - 1: last]), set(range(first, last + 1)))
        if name.startswith("TEST "):
            own[name[5:]] = body
        elif name:
            before = helpers.get(name)
            helpers[name] = (before[0] + "\n" + body[0], before[1] | body[1]) if before else body
    called = {name: set(re.findall(r"[A-Za-z_]\w*", body)) & helpers.keys() for name, (body, _) in
              [*own.items(), *helpers.items()]}
    found = {}
    for name, (body, numbers) in own.items():
        seen, todo = set(), list(called[name])
        while todo:
            helper = todo.pop()
            if helper not in seen:
                seen.add(helper)
                todo += called[helper]
        found[name] = Test(file, "\n".join([body, *(helpers[helper][0] for helper in sorted(seen))]),
                           numbers.union(*(helpers[helper][1] for helper in seen)))
    return found


def tests_of(root: Path) -> dict[str, Test]:
    found = {}
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "tests", "src"], cwd=root,
                            stdout=subprocess.PIPE, text=True).stdout.split("\n")
    for file in listed:
        if file.endswith(".cpp") and is_test(file) and (root / file).is_file():
            found.update(tests_in(file, (root / file).read_text(encoding="utf-8", errors="replace")))
    return found


class Texts:
    """Texts to be asked how much each speaks of something: Okapi BM25 with its usual constants."""

    def __init__(self, texts: dict[str, str]):
        found = {name: words(text) for name, text in texts.items()}
        length = {name: sum(text.values()) for name, text in found.items()}
        middle = sum(length.values()) / max(len(length), 1) or 1.0
        self.count = len(texts)
        self.holding: dict[str, list[tuple[str, float]]] = defaultdict(list)  # a word: who holds it, and how much of it
        for name, text in found.items():
            for word, times in text.items():
                share = times * 2.2 / (times + 1.2 * (0.25 + 0.75 * length[name] / middle))
                self.holding[word].append((name, share))

    def scores(self, question: Counter[str]) -> dict[str, float]:
        """Those that hold any of the words."""
        found: dict[str, float] = defaultdict(float)
        for word, times in question.items():
            holding = self.holding.get(word, ())
            weight = (1 + math.log(times)) * math.log(1 + (self.count - len(holding) + 0.5) / (len(holding) + 0.5))
            for name, share in holding:
                found[name] += weight * share
        return found


def choose(names: list[str], seconds: dict[str, float], change: Change, tests: dict[str, Test]) -> list[str]:
    """Those of a program's tests (`Name`, or `Name.case`) that a change calls for, in the program's order."""
    chosen, slow = set(), {}
    for name in names:
        test = tests.get(name.split(".")[0])
        if seconds.get(name, 0.0) < QUICK_SECONDS or test is None or change.lines.get(test.file, set()) & test.lines:
            chosen.add(name)  # also one that has no time yet, or no text that was found: better run than missed
        if test is not None:
            slow[name] = f"{name} {name} {test.text}"
    texts, left = Texts(slow), ALL_SECONDS
    for file in sorted(change.text, key=lambda file: -len(change.text[file])):
        found, spent = texts.scores(change.query(file)), 0.0
        best = max(found.values(), default=0.0)
        for name in sorted(found, key=lambda name: (-found[name], name)):
            cost = seconds.get(name, 0.0)
            if found[name] < FAINT * best or cost < QUICK_SECONDS:
                continue
            if spent + cost <= RELATED_SECONDS and (name in chosen or cost <= left):
                spent += cost
                left -= 0.0 if name in chosen else cost
                chosen.add(name)
    return [name for name in names if name in chosen]
