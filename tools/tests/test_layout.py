"""What `air.py layout` finds, on small repositories of its own."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import air
import layout

ORDERLY = {
    ".gitignore": "out/\n",
    "AGENTS.md": "# Rules\n",
    "CLAUDE.md": "- [Sea](docs/playbooks/sea.md): waves.\n",
    "README.md": "[Standards](docs/standards.md), [the sea](docs/playbooks/sea.md#waves), [site](https://example.com)\n",
    "crew.json": '{"gates": {"static": {"binary": ["*.png", "*.jpg", "*.bin"]}}}',
    "docs/standards.md": "Run `tools/clouds/check.py`. Not links: `[a](b.md)`.\n```\n[c](d.md)\n```\n",
    "docs/playbooks/sea.md": "# Sea\n\nSigma \u03c3 \u2264 1 \u2713\n",
    "docs/crew/roles/qa.md": "read by the crew's tools\n",
    "src/core/src/Json.cpp": "// text\n",
    "tests/golden/frame.png": "a reference image\n",
    "tools/clouds/check.py": 'if __name__ == "__main__":\n    pass\n',
    "tools/clouds/shared.py": "VALUE = 1\n",
    "tools/blender/trees/photos.json": '{"author": "\u0414. \u041a."}\n',
    "out/anything.png": "ignored\n",
}


class Layout(unittest.TestCase):
    def found(self, **changes: str | None) -> list[str]:
        """The problems of the orderly repository with `changes`: a path's text, or None to leave the file out."""
        with air.scratch_folder() as folder:
            root = Path(folder)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for name, text in {**ORDERLY, **changes}.items():
                if text is not None:
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                    (root / name).write_bytes(text.encode("utf-8"))
            return layout.problems(root)

    def one(self, start: str, says: str, **changes: str | None) -> None:
        found = self.found(**changes)
        self.assertEqual(len(found), 1, found)
        self.assertTrue(found[0].startswith(start), found[0])
        self.assertIn(says, found[0])

    def test_an_orderly_repository_has_no_problems(self) -> None:
        self.assertEqual(self.found(), [])

    def test_new_folders_and_loose_files(self) -> None:
        self.one("notes.md:", "no place at the top", **{"notes.md": "x"})
        self.one("game/:", "new top-level folder", **{"game/a.txt": "x", "game/b.txt": "x"})
        self.one("tools/ocean/:", "new folder in tools/", **{"tools/ocean/helper.py": "x"})

    def test_what_a_run_wrote(self) -> None:
        self.one("docs/shot.PNG:", "goes to out/", **{"docs/shot.PNG": "x"})
        self.one("tools/clouds/session.patch:", "goes to out/", **{"tools/clouds/session.patch": "x"})

    def test_pictures_of_documents(self) -> None:
        text = ORDERLY["docs/standards.md"] + "![The sea](images/sea.jpg)\n"
        shown = {"docs/standards.md": text}
        self.assertEqual(self.found(**shown, **{"docs/images/sea.jpg": "x"}), [])
        self.one("docs/images/sea.jpg:", "no document shows it", **{"docs/images/sea.jpg": "x"})
        self.one("docs/standards.md:", "leads nowhere", **shown)
        self.one("docs/sea.jpg:", "goes to out/", **{"docs/sea.jpg": "x"})
        self.one("docs/images/sea.png:", "goes to out/",
                 **{"docs/images/sea.png": "x", "docs/standards.md": text.replace(".jpg", ".png")})

    def test_text_that_is_not_english(self) -> None:
        self.one("src/core/src/Json.cpp:2:", "not in English", **{"src/core/src/Json.cpp": "//\n// \u4e91\n"})
        self.assertTrue(any("ASCII" in line for line in self.found(**{"docs/\u4e91.md": "x"})))

    def test_links_that_lead_nowhere(self) -> None:
        self.one("docs/playbooks/sea.md:", "docs/standards.md leads nowhere",
                 **{"docs/playbooks/sea.md": "[standards](docs/standards.md), [these](../standards.md)\n"})

    def test_what_no_document_names(self) -> None:
        self.one("docs/playbooks/fog.md:", "index of CLAUDE.md", **{"docs/playbooks/fog.md": "# Fog\n"})
        self.one("docs/plan.md:", "no other document", **{"docs/plan.md": "# Plan\n"})
        script = 'if __name__ == "__main__":\n    pass\n'
        self.one("tools/clouds/probe.py:", "no document says", **{"tools/clouds/probe.py": script})
        # A test alone does not tell anyone how to run it; a tool that runs it does.
        self.one("tools/clouds/probe.py:", "no document says",
                 **{"tools/clouds/probe.py": script, "tools/tests/test_probe.py": "probe.py\n"})
        self.assertEqual(self.found(**{"tools/clouds/probe.py": script, "tools/build.py": "probe.py\n"}), [])


if __name__ == "__main__":
    unittest.main()
