"""Tests of tools/impact.py on a small tree: whom a header reaches, and what must stay apart."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import impact

TREE = {
    "src/core/include/air/core/Types.h": "",
    "src/renderer/include/air/renderer/Camera.h": '#include "air/core/Types.h"\n',
    "src/renderer/include/air/renderer/Scene.h": '#include "air/renderer/Camera.h"\n',
    "src/renderer/src/Scene.cpp": '#include "air/renderer/Scene.h"\n',
    "src/renderer/src/Lens.cpp": '#include "air/renderer/Camera.h"\n',
    "src/features/a/src/Shared.h": '#include "air/core/Types.h"\n',
    "src/features/a/src/A.cpp": '#include "Shared.h"\n',
    "src/features/b/src/Shared.h": "",
    "src/features/b/src/B.cpp": '#include "Shared.h"\n',
    "src/renderer/shaders/Sky.hlsl": '#include "Sky.hlsli"\n',
    "src/renderer/shaders/Sky.hlsli": "",
}
CAMERA, SCENE = (f"src/renderer/include/air/renderer/{name}.h" for name in ("Camera", "Scene"))


class Impact(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name, text in TREE.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)

    def test_a_header_reaches_all_who_include_it_through_others(self):
        includes = impact.Includes(self.root)
        sources, shaders = includes.compiled(["src/core/include/air/core/Types.h"])
        self.assertEqual({file.rsplit("/", 1)[1] for file in sources}, {"Scene.cpp", "Lens.cpp", "A.cpp"})
        self.assertEqual(shaders, set())
        self.assertEqual(includes.compiled(["src/renderer/shaders/Sky.hlsli"])[1], {"src/renderer/shaders/Sky.hlsl"})

    def test_a_name_two_folders_have_is_the_one_beside_the_file(self):
        includes = impact.Includes(self.root)
        self.assertEqual(includes.compiled(["src/features/b/src/Shared.h"])[0], {"src/features/b/src/B.cpp"})

    def test_the_report_names_what_carries_a_header(self):
        ok, lines = impact.report(self.root, ["Camera.h"])
        self.assertTrue(ok)
        self.assertIn("2 of 4 sources", lines[0])
        self.assertFalse(impact.report(self.root, ["Nowhere.h"])[0])

    def test_without_names_it_reports_what_the_working_tree_changed(self):
        ok, lines = impact.report(self.root, [])
        self.assertTrue(ok)
        self.assertIn(f"{len(TREE)} files: 4 of 4 sources, 1 of 1 shaders", lines[-1])

    def test_headers_taken_apart_stay_apart(self):
        self.assertEqual(impact.joined_again(self.root, [(CAMERA, SCENE, "a lens needs no scene")]), [])
        (self.root / CAMERA).write_text('#include "air/renderer/Scene.h"\n')
        self.assertEqual(impact.joined_again(self.root, [(CAMERA, SCENE, "a lens needs no scene")]),
                         ["Camera.h -> Scene.h: a lens needs no scene"])

    def test_a_rule_about_a_header_that_is_gone_says_so(self):
        self.assertIn("is not there", " ".join(impact.joined_again(self.root, [(CAMERA, "src/Gone.h", "")])))


if __name__ == "__main__":
    unittest.main()
