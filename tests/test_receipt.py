from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from metricreplay.cli import run


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "joint_flip" / "study.json"


class ReceiptTests(unittest.TestCase):
    def test_verify_rejects_duplicate_fields_at_any_depth(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            path = Path(folder) / "receipt.json"
            self.assertEqual(run(["audit", str(EXAMPLE), "--json", str(path)]), 0)
            valid_receipt = path.read_text(encoding="utf-8")
            self.assertEqual(run(["verify", str(EXAMPLE), str(path)]), 0)

            conflicting_fields = (
                ("outcome", valid_receipt.replace("{", '{"outcome":"no_flip",', 1)),
                ("metric", valid_receipt.replace('"study": {', '"study": {"metric":"other",', 1)),
            )
            for key, content in conflicting_fields:
                with self.subTest(key=key):
                    # A permissive decoder would silently keep the original value.
                    self.assertEqual(json.loads(content), json.loads(valid_receipt))
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, f"Duplicate JSON key '{key}'"):
                        run(["verify", str(EXAMPLE), str(path)])
