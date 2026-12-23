"""Shader preparation output routing without compilation or a GPU."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("prepare_shaders", Path(__file__).resolve().parents[1] / "prepare_shaders.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class PrepareShaderInputs(unittest.TestCase):
    def test_default_output_can_share_the_manifest_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            build = Path(folder).resolve()
            (build / "shaders").mkdir()
            (build / "shaders/manifest.json").write_text("{}")
            report = dict(log="", success=True, compiled=0, hits=1, restored=0, changed=[])
            with patch.object(sys, "argv", ["prepare", "--build", str(build)]), \
                    patch.object(prepare.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, json.dumps(report).encode())) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prepare.main(), 0)
            self.assertEqual(run.call_args.args[0][-1], build / "shaders/shaders.airpack")

    def test_custom_output_still_rejects_loose_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            build = Path(folder).resolve()
            (build / "shaders").mkdir()
            (build / "shaders/manifest.json").write_text("{}")
            output = build / "installed"
            output.mkdir()
            (output / "override.dxil").write_bytes(b"stale")
            with patch.object(sys, "argv", ["prepare", "--build", str(build), "--output", str(output)]), \
                    patch.object(prepare.subprocess, "run") as run, contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                prepare.main()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
