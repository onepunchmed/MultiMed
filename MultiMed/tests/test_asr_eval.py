"""Tests for asr_eval. Run from the MultiMed/ folder with either

    python -m unittest discover -s tests
    python -m pytest tests

All inputs are synthetic.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from asr_eval import align, normalize, score, term_recall, tokenize  # noqa: E402
from asr_eval.cli import main  # noqa: E402

EXAMPLES = os.path.join(ROOT, "examples", "asr_eval")


class NormalizeTest(unittest.TestCase):
    def test_ascii_and_fullwidth_punctuation_removed(self):
        self.assertEqual(normalize("Hello, world!"), "hello world")
        self.assertEqual(normalize("病人有高血壓，每天服藥。"), "病人有高血壓 每天服藥")
        self.assertEqual(normalize("「發燒」？"), "發燒")

    def test_fullwidth_latin_folded(self):
        self.assertEqual(normalize("ＣＴ檢查"), "ct檢查")

    def test_vietnamese_diacritics_kept(self):
        self.assertEqual(normalize("Bệnh nhân bị sốt."), "bệnh nhân bị sốt")

    def test_hyphen_and_apostrophe(self):
        self.assertEqual(normalize("follow-up"), "follow up")
        self.assertEqual(normalize("Alzheimer's"), "alzheimers")

    def test_none_and_nan_like(self):
        self.assertEqual(normalize(None), "")
        self.assertEqual(normalize(12), "12")

    def test_script_converter_hook(self):
        conv = lambda s: s.replace("壓", "压")  # noqa: E731 - toy converter
        self.assertEqual(normalize("高血壓", script_converter=conv), "高血压")


class TokenizeTest(unittest.TestCase):
    def test_space_delimited_languages_use_words(self):
        for lang in ("English", "German", "French", "Vietnamese"):
            self.assertEqual(tokenize("bệnh nhân bị sốt", lang),
                             ["bệnh", "nhân", "bị", "sốt"])

    def test_chinese_mixed_tokens(self):
        self.assertEqual(tokenize("安排ct檢查", "Chinese"), ["安", "排", "ct", "檢", "查"])
        self.assertEqual(tokenize("hba1c 偏高", "Chinese"), ["hba1c", "偏", "高"])


class AlignTest(unittest.TestCase):
    def test_counts(self):
        e = align(list("abcd"), list("axcde"))
        self.assertEqual((e.substitutions, e.deletions, e.insertions, e.hits), (1, 0, 1, 3))
        self.assertEqual(e.ref_len, 4)

    def test_empty(self):
        self.assertEqual(align([], []).rate(), 0.0)
        self.assertEqual(align(["a"], []).deletions, 1)
        self.assertEqual(align([], ["a"]).rate(), float("inf"))


class ScoreTest(unittest.TestCase):
    def test_english_wer_is_word_level(self):
        # One wrong word out of five. A scorer that spaces out every
        # character would report a much smaller, character-level number.
        r = score(["take two tablets every day"], ["take two tablet every day"], "English")
        self.assertAlmostEqual(r.wer, 1 / 5)
        self.assertAlmostEqual(r.cer, 1 / len("take two tablets every day"))

    def test_chinese_punctuation_not_counted(self):
        r = score(["病人發燒，咳嗽。"], ["病人發燒咳嗽"], "Chinese")
        self.assertEqual(r.cer, 0.0)
        self.assertEqual(r.wer, 0.0)
        self.assertEqual(r.word_metric_name, "MER")

    def test_corpus_level_aggregation(self):
        r = score(["a b", "c d e f"], ["a x", "c d e f"], "English")
        self.assertAlmostEqual(r.wer, 1 / 6)

    def test_traditional_vs_simplified_with_converter(self):
        conv = lambda s: s.translate(str.maketrans("壓檢", "压检"))  # noqa: E731
        self.assertGreater(score(["高血壓檢查"], ["高血压检查"], "Chinese").cer, 0)
        self.assertEqual(
            score(["高血壓檢查"], ["高血压检查"], "Chinese", script_converter=conv).cer, 0
        )

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            score(["a"], [], "English")


class TermRecallTest(unittest.TestCase):
    def test_word_boundary_for_space_languages(self):
        tr = term_recall(["give aspirin now"], ["give aspirinx now"], ["aspirin"], "English")
        self.assertEqual(tr.terms["aspirin"].hit_count, 0)
        self.assertEqual(tr.recall, 0.0)

    def test_multiword_term(self):
        tr = term_recall(["order a CT scan"], ["order a city scan"], ["CT scan"], "English")
        self.assertEqual(tr.terms["ct scan"].ref_count, 1)
        self.assertEqual(tr.recall, 0.0)

    def test_chinese_substring_and_extra(self):
        tr = term_recall(
            ["高血壓病人", "沒有症狀"],
            ["高血壓病人", "高血壓沒有症狀"],
            ["高血壓"],
            "Chinese",
        )
        s = tr.terms["高血壓"]
        self.assertEqual((s.ref_count, s.hit_count, s.extra_count), (1, 1, 1))
        self.assertEqual(tr.recall, 1.0)

    def test_term_absent_from_refs(self):
        tr = term_recall(["a b"], ["a b"], ["insulin"], "English")
        self.assertIsNone(tr.terms["insulin"].recall)
        self.assertIsNone(tr.recall)


class CliTest(unittest.TestCase):
    def run_cli(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main(list(argv)), 0)
        return buf.getvalue()

    def test_single_file_mode_json(self):
        out = json.loads(self.run_cli(
            "--pred", os.path.join(EXAMPLES, "en_predictions.csv"),
            "--language", "English",
            "--terms", os.path.join(EXAMPLES, "en_terms.txt"),
            "--json",
        ))
        self.assertEqual(out["utterances"], 3)
        self.assertIn("wer", out)
        terms = {row["term"]: row for row in out["terms"]}
        self.assertEqual(terms["hypertension"]["hit_count"], 0)
        self.assertEqual(terms["aspirin"]["hit_count"], 1)
        self.assertEqual(terms["ct scan"]["hit_count"], 0)
        self.assertEqual(terms["hba1c"]["hit_count"], 1)
        self.assertAlmostEqual(out["term_recall"], 0.5)

    def test_chinese_example_text_output(self):
        text = self.run_cli(
            "--pred", os.path.join(EXAMPLES, "zh_predictions.csv"),
            "--language", "Chinese",
            "--terms", os.path.join(EXAMPLES, "zh_terms.txt"),
        )
        self.assertIn("MER:", text)
        self.assertIn("Term recall:", text)

    def test_two_file_mode_with_key_and_missing_row(self):
        with tempfile.TemporaryDirectory() as d:
            ref = os.path.join(d, "ref.csv")
            pred = os.path.join(d, "pred.csv")
            per = os.path.join(d, "per.csv")
            with open(ref, "w", encoding="utf-8", newline="") as fh:
                fh.write("path,Original Text\nu1,take aspirin\nu2,check blood pressure\n")
            with open(pred, "w", encoding="utf-8", newline="") as fh:
                fh.write("path,Prediction\nu1,take aspirin\n")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                out = json.loads(self.run_cli(
                    "--ref", ref, "--pred", pred, "--key", "path",
                    "--language", "English", "--json", "--per-utterance", per,
                ))
            self.assertIn("1 reference rows have no prediction", err.getvalue())
            # u2 counts as three deletions out of five reference words.
            self.assertAlmostEqual(out["wer"], 3 / 5)
            with open(per, encoding="utf-8") as fh:
                self.assertEqual(len(fh.read().strip().splitlines()), 3)

    def test_missing_column_message(self):
        with self.assertRaises(SystemExit) as cm:
            main(["--pred", os.path.join(EXAMPLES, "en_predictions.csv"),
                  "--language", "English", "--hyp-col", "Nope"])
        self.assertIn("Nope", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
