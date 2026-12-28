"""Incremental segment DOM rendering and linear math substitution in serve/web/app.js + math.js."""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebStreamingInNode(unittest.TestCase):
    def test_incremental_segments_tools_reasoning_and_math(self):
        r = subprocess.run(
            [shutil.which("node"), str(Path(__file__).with_name("test_web_streaming.js"))],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
