"""Which tests a change calls for (tools/related.py): out of small made-up sources, and out of the engine's own."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import air
import related

DIFF = """diff --git a/src/renderer/src/Ocean.cpp b/src/renderer/src/Ocean.cpp
--- a/src/renderer/src/Ocean.cpp
+++ b/src/renderer/src/Ocean.cpp
@@ -10,2 +10,3 @@ float CutHeight(float x)
-    return x;
-}
+    return FoamCover(x);
+}
+
@@ -40 +41,0 @@ void Gone()
-    Spray();
diff --git a/tests/OceanTests.cpp b/tests/OceanTests.cpp
--- a/tests/OceanTests.cpp
+++ b/tests/OceanTests.cpp
@@ -4 +4 @@ TEST(Ocean_CutIsClosed)
-    EXPECT(Closed(1));
+    EXPECT(Closed(2));
diff --git a/docs/notes.md b/docs/notes.md
--- a/docs/notes.md
+++ b/docs/notes.md
@@ -1 +1 @@
-words
+volcano
"""

SOURCE = """#include "TestHelpers.h"

namespace
{
constexpr int kSteps = 4;

struct Wave
{
    float height;
};

float Settle(float x)
{
    return x;
}

float At(int step)
{
    return 1.0f;
}

float Foam(int steps)
{
    return Settle(float(steps)) * At(steps);
}
} // namespace

TEST(Ocean_FoamSettles)
{
    EXPECT(Foam(kSteps) > 0);
}

TEST_CASES(Ocean_WavesRise, 3)
{
    EXPECT(Wave{1.0f}.height > 0);
}
"""


class Changes(unittest.TestCase):
    def test_a_diff_becomes_lines_and_text(self) -> None:
        change = related.read_diff(DIFF)
        self.assertEqual(change.lines, {"src/renderer/src/Ocean.cpp": {10, 11, 12, 41}, "tests/OceanTests.cpp": {4}})
        self.assertEqual(list(change.text), ["src/renderer/src/Ocean.cpp"],
                         "a test that changed runs anyway, and documents are no sources")
        for word in ("foamcover", "foam", "cutheight", "spray", "ocean"):
            self.assertIn(word, change.query("src/renderer/src/Ocean.cpp"))

    def test_new_files_count_as_changed(self) -> None:
        with air.scratch_folder() as folder:
            root = Path(folder)

            def git(*arguments: str) -> None:
                subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.invalid", *arguments], cwd=root,
                               check=True, stdout=subprocess.DEVNULL)

            git("init", "-q", "-b", "main")
            (root / "Old.cpp").write_text("int before;\nint same;\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-q", "-m", "one")
            (root / "Old.cpp").write_text("int after;\nint same;\n", encoding="utf-8")
            (root / "New.h").write_text("int brandNew;\n", encoding="utf-8")
            (root / "notes.txt").write_text("nothing\n", encoding="utf-8")
            (root / "tests" / "golden").mkdir(parents=True)
            (root / "tests" / "golden" / "harbour.bin").write_bytes(bytes(range(256)))
            change = related.changed(root, "HEAD")
        self.assertEqual(change.lines, {"Old.cpp": {1}, "New.h": {1}})
        self.assertEqual(change.text, {"Old.cpp": ["", "int before;", "int after;"], "New.h": ["int brandNew;"],
                                       "tests/golden/harbour.bin": []})
        self.assertEqual(set(change.query("tests/golden/harbour.bin")), {"golden", "harbour"}, "for the test it is of")


class Texts(unittest.TestCase):
    def test_a_test_brings_the_helpers_it_calls(self) -> None:
        tests = related.tests_in("tests/OceanTests.cpp", SOURCE)
        self.assertEqual(sorted(tests), ["Ocean_FoamSettles", "Ocean_WavesRise"])
        foam, waves = tests["Ocean_FoamSettles"], tests["Ocean_WavesRise"]
        numbered = SOURCE.split("\n")
        helper = numbered.index("float Settle(float x)") + 1
        self.assertIn(helper, foam.lines, "called by a helper that the test calls")
        self.assertIn(numbered.index("float At(int step)") + 1, foam.lines, "however short its name")
        self.assertNotIn(helper, waves.lines)
        self.assertIn(numbered.index("struct Wave") + 1, waves.lines)
        self.assertIn(numbered.index("constexpr int kSteps = 4;") + 1, foam.lines)

    def test_every_test_of_the_engine_is_found(self) -> None:
        """A test whose text is not found always runs: safe, but the choice would be no choice."""
        root = Path(__file__).resolve().parents[2]
        names = set()
        for file in [*(root / "tests").glob("*.cpp"), *(root / "src" / "features").glob("*/tests/*.cpp")]:
            text = file.read_text(encoding="utf-8")
            names |= {line.split("(")[1].split(",")[0].split(")")[0].strip() for line in text.split("\n")
                      if line.startswith(("TEST(", "TEST_CASES(")) and not line.endswith("(")}
        self.assertGreater(len(names), 500)
        self.assertEqual(names - related.tests_of(root).keys(), set())


class Choice(unittest.TestCase):
    TESTS = {"Ocean_Foam": related.Test("tests/OceanTests.cpp", "FoamCover Ocean cut foam", {1, 2, 3}),
             "Ocean_Swell": related.Test("tests/OceanTests.cpp", "Ocean swell spectrum", {5, 6}),
             "Cloud_Edge": related.Test("tests/CloudTests.cpp", "cloud density edge march", {1, 2}),
             "Physics_Stack": related.Test("tests/StackTests.cpp", "bodies contact friction", {1, 2}),
             "Json_Parses": related.Test("tests/JsonTests.cpp", "json value number", {1, 2})}
    SECONDS = {"Ocean_Foam": 20.0, "Ocean_Swell": 30.0, "Cloud_Edge": 40.0, "Physics_Stack": 9.0, "Json_Parses": 0.1}

    def choose(self, change: related.Change, seconds: dict[str, float] | None = None) -> list[str]:
        return related.choose(list(self.TESTS), seconds or self.SECONDS, change, self.TESTS)

    def test_quick_ones_always_and_slow_ones_that_speak_of_the_change(self) -> None:
        change = related.Change({"src/renderer/src/Surface.cpp": ["return FoamCover(x);"]})
        self.assertEqual(self.choose(change), ["Ocean_Foam", "Json_Parses"])
        change = related.Change({"src/renderer/src/Surface.cpp": ["density"]})
        self.assertEqual(self.choose(change), ["Cloud_Edge", "Json_Parses"])

    def test_a_test_that_changed_runs_whatever_it_costs(self) -> None:
        change = related.Change({}, {"tests/StackTests.cpp": {2}})
        slow = {**self.SECONDS, "Physics_Stack": 9000.0}
        self.assertEqual(self.choose(change, slow), ["Physics_Stack", "Json_Parses"])

    def test_the_slow_ones_of_a_file_have_a_limit_and_every_file_has_its_own(self) -> None:
        ocean = {"src/Ocean.cpp": ["swell spectrum FoamCover foam cut"]}
        self.assertEqual(self.choose(related.Change(ocean)), ["Ocean_Foam", "Ocean_Swell", "Json_Parses"])
        long = {**self.SECONDS, "Ocean_Foam": related.RELATED_SECONDS - 10}
        self.assertEqual(self.choose(related.Change(ocean), long), ["Ocean_Foam", "Json_Parses"], "both do not fit")
        both = {**ocean, "src/Clouds.cpp": ["density edge"]}
        self.assertEqual(self.choose(related.Change(both), long), ["Ocean_Foam", "Cloud_Edge", "Json_Parses"])
        with mock.patch.object(related, "ALL_SECONDS", related.RELATED_SECONDS):
            self.assertEqual(self.choose(related.Change(both), long), ["Ocean_Foam", "Json_Parses"], "one for all")

    def test_what_is_not_known_runs(self) -> None:
        """A new test has no time yet, and one that a macro makes no text: neither is left out."""
        names = [*self.TESTS, "Made_ByAMacro.7"]
        chosen = related.choose(names, {**self.SECONDS, "Made_ByAMacro.7": 50.0}, related.Change(), self.TESTS)
        self.assertEqual(chosen, ["Json_Parses", "Made_ByAMacro.7"])
        del (seconds := dict(self.SECONDS))["Cloud_Edge"]
        self.assertIn("Cloud_Edge", self.choose(related.Change(), seconds))


if __name__ == "__main__":
    unittest.main()
