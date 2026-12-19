"""Regression and failure tests. No model or external packages are needed."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from analyze import HOME, algebra, exact_p, original_prompts, paired, polynomial, science


class AnalysisTests(unittest.TestCase):
    def test_pairing_and_exact_test(self):
        cells = paired([(True, True), (False, True), (True, False), (False, False)])
        self.assertEqual([cells[k] for k in ("gain", "loss", "both_right", "both_wrong")],
                         [1, 1, 1, 1])
        self.assertEqual(exact_p(0, 0), 1)
        self.assertEqual(exact_p(0, 4), 0.125)
        self.assertAlmostEqual(exact_p(21, 6), 0.0059246123)

    def test_split_and_key(self):
        test, tr = science(HOME / "science", "test")
        _, dev = science(HOME / "science", "dev")
        self.assertFalse({t["id"] for t in tr} & {d["id"] for d in dev})
        a = test["matched"]
        self.assertEqual((a["before"], a["after"], a["gain"], a["loss"]), (163, 178, 21, 6))
        self.assertEqual(test["changed_letters"], 29)
        self.assertEqual(test["retrieved_to_matched"]["gain"], 19)
        self.assertEqual(test["retrieved_to_matched"]["loss"], 3)
        self.assertEqual(test["exact"]["matched"]["n"], 67)
        self.assertEqual(test["single_use"]["after"], 159)

    def test_preserve_sign_and_order(self):
        self.assertEqual(polynomial("a² - 2ab + b²"), (1, -2, 1))
        self.assertEqual(polynomial("(3a+2b)^2 = 4b^2+12ba+9a^2"), (9, 12, 4))
        self.assertEqual(polynomial("b² + a² − ab"), (1, -1, 1))

    def test_unknown_format_is_flagged(self):
        for text in ["", "2ab", "a² + ab + ab + b²", "a² + two ab + b²", "a²b²+ab"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                polynomial(text)

    def test_algebra_outputs(self):
        stats, rows = algebra(HOME / "algebra")
        self.assertEqual(len(rows), 48)
        self.assertEqual(stats["wrong_magnitude"], 23)
        self.assertEqual(stats["wrong_outer"] + stats["wrong_sign"], 0)
        self.assertEqual(stats["middle_changes"], 8)
        self.assertEqual(stats["all"]["gain"], 1)
        self.assertEqual(stats["all"]["loss"], 0)
        prompts = original_prompts(HOME / "algebra")
        self.assertEqual(prompts["bare_response"], "1 + 1 = 2")
        self.assertEqual(prompts["literal_identity"], [False, True, True])

    def test_mispaired_prompts_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "extension").mkdir()
            name = "extension/responses.jsonl"
            lines = (HOME / "algebra" / name).read_text(encoding="utf8").splitlines()
            lines[0], lines[1] = lines[1], lines[0]
            (folder / name).write_text("\n".join(lines), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Wrong prompt"):
                algebra(folder)

    def test_corrupt_answer_key_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "copy"
            shutil.copytree(HOME / "science", folder)
            name = folder / "data/dev.jsonl"
            lines = name.read_text(encoding="utf8").splitlines()
            first = json.loads(lines[0])
            first["answerKey"] = "Z"
            lines[0] = json.dumps(first)
            name.write_text("\n".join(lines), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Key mismatch"):
                science(folder, "dev")

    def test_replay_protects_originals(self):
        result = subprocess.run([sys.executable, str(HOME / "replay.py"), str(HOME)],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)

    def test_bad_source_archive_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "wrong.zip"
            bad.write_bytes(b"incorrect version")
            result = subprocess.run([sys.executable, str(HOME / "science/prepare.py"), str(bad)],
                                    cwd=directory, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("checksum mismatch", result.stderr)
            self.assertFalse((bad.parent / "data").exists())


if __name__ == "__main__":
    unittest.main()
