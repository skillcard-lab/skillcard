import unittest

from skillcard.report import render_html, render_markdown


def sample_result() -> dict:
    return {
        "pythia_version": "pythia 1.3.1",
        "model_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "pack": {
            "name": "pythia-commands",
            "title": "Turn a request into one Pythia command",
            "summary": "demo",
            "task": "command",
        },
        "train": {
            "seconds": 12.5,
            "base_val": 4.5,
            "best_val": 0.2,
            "log": {"log": [{"step": 0, "val": 4.5}, {"step": 10, "val": 0.2}]},
        },
        "base": {
            "test": {"n": 2, "exact": 0, "exact_rate": 0.0, "by_split": {}},
            "completion_loss": {"loss": 3.2, "tokens": 10},
            "all_token_eval": {"loss": 4.0, "perplexity": 50.0},
        },
        "trained": {
            "test": {
                "n": 2,
                "exact": 1,
                "exact_rate": 0.5,
                "by_split": {"paraphrase": {"n": 2, "exact": 1, "exact_rate": 0.5}},
            },
            "completion_loss": {"loss": 0.4, "tokens": 10},
            "all_token_eval": {"loss": 2.0, "perplexity": 7.4},
        },
        "examples": [
            {
                "split": "paraphrase",
                "input": "show info",
                "expected": "pythia info m",
                "base": "hello",
                "trained": "pythia info m",
                "trained_exact": True,
            }
        ],
    }


class ReportTests(unittest.TestCase):
    def test_markdown_contains_measured_counts(self):
        text = render_markdown(sample_result())
        self.assertIn("0/2", text)
        self.assertIn("1/2", text)
        self.assertIn("Completion loss", text)

    def test_html_escapes_model_text(self):
        result = sample_result()
        result["examples"][0]["base"] = "<script>alert(1)</script>"
        page = render_html(result)
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", page)
        self.assertIn("1/2", page)


if __name__ == "__main__":
    unittest.main()
