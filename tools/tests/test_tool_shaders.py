"""The tools' own shaders are compiled by hand, not by the build: a file moved from under their includes is seen here."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)


class ToolShaders(unittest.TestCase):
    def test_every_include_is_found(self):
        folders = [ROOT / "src" / "renderer" / "shaders", ROOT / "src" / "renderer" / "include"]
        shaders = sorted((ROOT / "tools").rglob("*.hlsl"))
        self.assertTrue(shaders)
        missing = [f"{shader.relative_to(ROOT).as_posix()}: {name}" for shader in shaders
                   for name in INCLUDE.findall(shader.read_text(encoding="utf-8"))
                   if not any((folder / name).is_file() for folder in [shader.parent, *folders])]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
