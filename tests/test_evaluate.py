"""Exercise the CLI on synthetic MOT-format data without downloading annotations."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class AnchorTest(unittest.TestCase):
    def test_stationary_player(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = Path(tmp) / "still" / "gt"
            gt.mkdir(parents=True)
            (gt / "gt.txt").write_text("".join(
                f"{i},1,150,250,50,100,1,1,1\n" for i in range(1, 23)))
            for kind in ("cv", "ou", "none"):
                output = subprocess.check_output([
                    sys.executable, str(Path(__file__).resolve().parents[1] / "evaluate.py"),
                    "--val-root", tmp, "--sequence", "still", "--anchor-only", "--model", kind
                ], text=True)
                self.assertIn("Samples: 16", output)
                self.assertIn("Mean error=0.000px  mean IoU=1.0000", output)
