"""Temporary folders an agent's session can use under its vendor's sandbox: the site hook the launcher adds,
and the tools the build starts without it."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from crewtest import TOOLS

from crew import store  # noqa: E402

HOOK = TOOLS / "crew" / "sandbox"

PROBE = """
import json, os, sys, tempfile
from pathlib import Path
parent = Path(sys.argv[1])
made = tempfile.mkdtemp(dir=parent)
named = tempfile.mkdtemp(prefix="pre ", suffix=" post", dir=parent)
bare = tempfile.mkdtemp(prefix="", dir=parent)
as_bytes = os.fsdecode(tempfile.mkdtemp(dir=os.fsencode(str(parent))))
with tempfile.TemporaryDirectory(dir=parent) as folder:
    (Path(folder) / "child.txt").write_text("x")
default = tempfile.mkdtemp()
os.rmdir(default)
print(json.dumps({"module": tempfile.mkdtemp.__module__, "made": made, "named": named, "bare": bare,
                  "bytes": as_bytes, "removed": not Path(folder).exists(),
                  "default": os.path.samefile(Path(default).parent, tempfile.gettempdir())}))
"""


def access_list(path: Path) -> list[str]:
    """Who may do what in a folder, as `icacls` prints it, without the folder's name."""
    output = subprocess.run(["icacls", str(path)], capture_output=True, text=True, check=True).stdout
    lines = [line.strip() for line in output.replace(str(path), "", 1).splitlines()]
    return sorted(line for line in lines if line and "Successfully processed" not in line and ":" in line)


class SiteHook(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = store.new_folder("crew-sandbox-")
        self.addCleanup(shutil.rmtree, self.folder, True)

    def probe(self, *options: str) -> dict:
        environment = dict(os.environ, PYTHONPATH=str(HOOK))
        process = subprocess.run([sys.executable, *options, "-c", PROBE, str(self.folder)], env=environment,
                                 capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        return json.loads(process.stdout)

    def test_temporary_folders_keep_their_names_and_their_cleanup(self) -> None:
        result = self.probe()
        made, named, bare = Path(result["made"]), Path(result["named"]), Path(result["bare"])
        for path in (made, named, bare, Path(result["bytes"])):
            self.assertTrue(path.is_dir(), path)
            self.assertTrue(os.path.samefile(path.parent, self.folder), path)
        self.assertTrue(made.name.startswith("tmp"))
        self.assertTrue(named.name.startswith("pre ") and named.name.endswith(" post"), named.name)
        self.assertFalse(bare.name.startswith("tmp"), "an empty prefix is a prefix")
        self.assertTrue(result["removed"], "TemporaryDirectory removes what the hook made")
        self.assertTrue(result["default"], "without a folder given, the session's own")

    @unittest.skipUnless(os.name == "nt", "the owner's mode is an access list on Windows only")
    def test_on_windows_a_temporary_folder_has_its_parents_permissions(self) -> None:
        result = self.probe()
        self.assertEqual(result["module"], "sitecustomize")
        plain = self.folder / "plain"
        plain.mkdir()
        self.assertEqual(access_list(Path(result["made"])), access_list(plain))

    @unittest.skipIf(os.name == "nt", "elsewhere the owner's mode keeps nobody out of their own folder")
    def test_elsewhere_the_stock_function_stays(self) -> None:
        self.assertEqual(self.probe()["module"], "tempfile")

    def test_an_isolated_python_does_not_load_it(self) -> None:
        """Which is why the tools the build starts (`python -I`) make their scratch folders themselves."""
        self.assertEqual(self.probe("-I")["module"], "tempfile")


class BuildTools(unittest.TestCase):
    """The build starts these in isolated mode, inside an agent's sandbox too."""

    def test_they_make_no_folder_with_tempfile(self) -> None:
        for name in ("shader_cache.py", "shader_registry.py", "shader_pack.py"):
            text = (TOOLS / name).read_text(encoding="utf-8")
            for call in ("TemporaryDirectory(", "mkdtemp("):
                self.assertNotIn(call, text, f"tools/{name}: use a plain mkdir, see tools/crew/sandbox")

    def test_the_shader_caches_scratch_folder_is_plain_and_removed(self) -> None:
        spec = importlib.util.spec_from_file_location("shader_cache", TOOLS / "shader_cache.py")
        cache = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cache)
        parent = store.new_folder("crew-sandbox-")
        self.addCleanup(shutil.rmtree, parent, True)
        with cache.scratch_folder(parent) as first, cache.scratch_folder(parent) as second:
            self.assertNotEqual(first, second)
            (first / "object.bin").write_bytes(b"x")
            self.assertEqual({first, second}, set(parent.iterdir()))
            if os.name == "nt":
                plain = parent.parent / (parent.name + "-plain")
                plain.mkdir()
                self.addCleanup(shutil.rmtree, plain, True)
                self.assertEqual(access_list(first), access_list(plain))
        self.assertEqual(list(parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
