"""Smoke tests for the command-line interface."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from lda_lab.cli import main
from lda_lab.corpus import DEMO_DOCUMENTS


def run_cli(argv):
    """Run the CLI, capturing stdout; returns (exit_code, stdout)."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = main(argv)
    return code, buffer.getvalue()


class TestDemoCommand(unittest.TestCase):
    def test_demo_text_output(self):
        code, out = run_cli(["demo", "--iterations", "150"])
        self.assertEqual(code, 0)
        self.assertIn("Topic 0", out)
        self.assertIn("perplexity:", out)
        self.assertIn("coherence", out)

    def test_demo_json_output(self):
        code, out = run_cli(["demo", "--iterations", "150", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["n_docs"], 30)
        self.assertEqual(len(payload["topics"]), 3)
        self.assertGreater(payload["perplexity"], 1.0)
        for topic in payload["topics"]:
            self.assertEqual(len(topic["top_words"]), 8)

    def test_demo_topics_are_the_three_themes(self):
        code, out = run_cli(["demo", "--iterations", "300", "--json"])
        payload = json.loads(out)
        all_top = {
            entry["word"]
            for topic in payload["topics"]
            for entry in topic["top_words"]
        }
        # One characteristic word from each theme must appear.
        self.assertIn("match", all_top)
        self.assertIn("software", all_top)
        self.assertTrue(all_top & {"garlic", "kitchen", "chef", "cook"})


class TestTrainTopicsInferEvaluate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.docs_path = Path(self.tmp.name) / "docs.txt"
        self.docs_path.write_text("\n".join(DEMO_DOCUMENTS) + "\n", encoding="utf-8")
        self.model_path = Path(self.tmp.name) / "model.json"

    def train(self, *extra):
        return run_cli(
            [
                "train", str(self.docs_path),
                "--topics", "3", "--iterations", "150",
                "--min-df", "2", "--out", str(self.model_path),
                *extra,
            ]
        )

    def test_train_and_save(self):
        code, out = self.train()
        self.assertEqual(code, 0)
        self.assertIn("model saved to", out)
        self.assertTrue(self.model_path.is_file())

    def test_train_json(self):
        code, out = self.train("--json")
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["n_docs"], 30)
        self.assertEqual(payload["model_out"], str(self.model_path))

    def test_topics_command(self):
        self.train()
        code, out = run_cli(["topics", "--model", str(self.model_path)])
        self.assertEqual(code, 0)
        self.assertIn("Topic 0:", out)
        code, out = run_cli(["topics", "--model", str(self.model_path), "--json"])
        payload = json.loads(out)
        self.assertEqual(len(payload["topics"]), 3)

    def test_infer_command(self):
        self.train()
        code, out = run_cli(
            ["infer", "--model", str(self.model_path),
             "the football team scored a goal in the match"]
        )
        self.assertEqual(code, 0)
        self.assertIn("dominant topic:", out)
        code, out = run_cli(
            ["infer", "--model", str(self.model_path), "--json",
             "garlic herbs kitchen chef"]
        )
        payload = json.loads(out)
        self.assertAlmostEqual(sum(payload["theta"]), 1.0, places=6)
        self.assertIn(payload["dominant_topic"], range(3))

    def test_infer_stopwords_not_counted_as_oov(self):
        self.train()
        code, out = run_cli(
            ["infer", "--model", str(self.model_path), "--json",
             "the football team and the match"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["tokens"], 3)
        self.assertEqual(payload["oov_tokens"], 0)

    def test_infer_without_text_is_error(self):
        self.train()
        with contextlib.redirect_stderr(io.StringIO()):
            code, _ = run_cli(["infer", "--model", str(self.model_path)])
        self.assertEqual(code, 2)

    def test_evaluate_command(self):
        self.train()
        code, out = run_cli(
            ["evaluate", "--model", str(self.model_path), str(self.docs_path), "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertLess(
            payload["held_out_perplexity"],
            payload["uniform_baseline_perplexity"],
        )
        self.assertEqual(payload["n_docs"], 30)

    def test_train_directory_input(self):
        docs_dir = Path(self.tmp.name) / "corpus"
        docs_dir.mkdir()
        for idx, text in enumerate(DEMO_DOCUMENTS[:12]):
            (docs_dir / f"doc{idx:02d}.txt").write_text(text, encoding="utf-8")
        code, out = run_cli(
            ["train", str(docs_dir), "--topics", "3", "--iterations", "60", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["n_docs"], 12)

    def test_train_missing_input_is_error(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code, _ = run_cli(["train", "/nonexistent/docs.txt"])
        self.assertEqual(code, 2)


class TestGenerateCommand(unittest.TestCase):
    def test_generate_to_stdout(self):
        code, out = run_cli(["generate", "--docs", "5", "--doc-length", "10"])
        self.assertEqual(code, 0)
        lines = [line for line in out.splitlines() if line.strip()]
        self.assertEqual(len(lines), 5)
        self.assertTrue(all(len(line.split()) == 10 for line in lines))

    def test_generate_to_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "synthetic.txt"
            code, out = run_cli(
                ["generate", "--docs", "12", "--out", str(out_path)]
            )
            self.assertEqual(code, 0)
            self.assertIn("planted topic", out)
            lines = out_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 12)

    def test_generate_json(self):
        code, out = run_cli(["generate", "--docs", "6", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["n_docs"], 6)
        self.assertEqual(len(payload["texts"]), 6)
        self.assertEqual(len(payload["planted_topics"]), 3)


class TestParser(unittest.TestCase):
    def test_no_command_shows_help_and_fails(self):
        code, out = run_cli([])
        self.assertEqual(code, 2)
        self.assertIn("usage:", out)


if __name__ == "__main__":
    unittest.main()
