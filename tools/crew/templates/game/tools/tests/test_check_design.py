"""The design check finds what it promises to find."""

from __future__ import annotations

import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_design
import project

SCHEMA = {"type": "object", "required": ["schema", "speed"], "additionalProperties": False, "properties": {
    "schema": {"type": "integer"}, "speed": {"type": "number", "minimum": 1, "maximum": 5},
    "mood": {"enum": ["calm", "wild"]}, "steps": {"type": "array", "maxItems": 2, "items": {"type": "integer"}}}}


class CheckDesign(unittest.TestCase):
    def setUp(self) -> None:
        # Not `tempfile`: its folders cannot be entered in every sandbox agents run in.
        self.folder = ROOT / "build" / f"test-{uuid.uuid4().hex[:8]}"
        self.folder.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)

    def problems(self, text: str, schema: dict | None = None) -> list[str]:
        file = self.folder / "case.json"
        file.write_text(text, encoding="utf-8")
        if schema is not None:
            (self.folder / "case.schema.json").write_text(json.dumps(schema), encoding="utf-8")
        return check_design.problems(file)

    def test_good_data_passes(self) -> None:
        self.assertEqual(self.problems('{"schema": 1}'), [])
        self.assertEqual(self.problems('{"schema": 1, "speed": 2, "mood": "calm", "steps": [1, 2.0]}', SCHEMA), [])

    def test_broken_data_is_named(self) -> None:
        for text, says in (("{", "not JSON"), ("[]", "must be an object"), ("{}", "schema")):
            self.assertTrue(any(says in problem for problem in self.problems(text)), text)

    def test_the_schema_holds(self) -> None:
        for members, says in (('"speed": 9', "speed: 9 is above the maximum, 5"), ('"speed": 0.5', "below the minimum"),
                              ('"speed": true', "speed: must be of type number"), ('"mood": "calm"', '"speed" is missing'),
                              ('"speed": 2, "sped": 3', 'unknown name "sped" (known: mood, schema, speed, steps)'),
                              ('"speed": 2, "mood": "odd"', '"odd" is none of "calm", "wild"'),
                              ('"speed": 2, "steps": [1, 2, 3]', "steps: 3 entries, allowed are 0 to 2"),
                              ('"speed": 2, "steps": [1.5]', "steps[0]: must be of type integer")):
            found = self.problems(f'{{"schema": 1, {members}}}', SCHEMA)
            self.assertEqual(len(found), 1, found)
            self.assertIn(says, found[0])

    def test_a_keyword_the_check_does_not_know_is_no_silent_pass(self) -> None:
        self.assertIn("pattern", self.problems('{"schema": 1}', {"type": "object", "pattern": "x"})[0])

    def test_the_projects_design_and_schemas_agree(self) -> None:
        self.assertEqual(check_design.main([str(ROOT / "design")]), 0)


class TryingNumbers(unittest.TestCase):
    def test_a_change_goes_into_a_copy(self) -> None:
        data = {"walker": {"speed": 1.5}, "name": "a"}
        self.assertEqual(project.changed(data, ["walker.speed=2", "name=b"]), {"walker": {"speed": 2}, "name": "b"})
        self.assertEqual(data["walker"]["speed"], 1.5)

    def test_a_misspelt_path_is_refused(self) -> None:
        for path in ("walker.sped=2", "runner.speed=2", "walker.speed.x=2"):
            with self.assertRaises(SystemExit):
                project.changed({"walker": {"speed": 1.5}}, [path])


if __name__ == "__main__":
    unittest.main()
