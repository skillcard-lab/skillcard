import unittest

from skillcard.score import (
    command_is_valid,
    exact_match,
    field_scores,
    parse_fields,
    score_prediction,
    summarize,
)


class ScoreTests(unittest.TestCase):
    def test_exact_match_uses_the_first_line(self):
        self.assertTrue(exact_match("pythia info model\nextra", "pythia info model"))
        self.assertFalse(exact_match("pythia info other", "pythia info model"))

    def test_normalize_collapses_spaces(self):
        self.assertTrue(exact_match("  pythia   info   model  ", "pythia info model"))

    def test_command_validity(self):
        self.assertTrue(command_is_valid("pythia train model notes.txt --steps 40"))
        self.assertFalse(command_is_valid("python train model"))
        self.assertFalse(command_is_valid("pythia explode model"))

    def test_field_parse_and_score(self):
        text = "owner=Ada | task=send the budget | due=Monday"
        self.assertEqual(parse_fields(text)["owner"], "Ada")
        row = {"owner": "Ada", "task": "send the budget", "due": "Friday"}
        fields = field_scores(text, row, ["owner", "task", "due"])
        self.assertEqual(fields, {"owner": True, "task": True, "due": False})

    def test_field_parser_accepts_broken_separators(self):
        row = {"owner": "Ada", "task": "send the budget", "due": "Monday"}
        broken = "owner=Ada | task=send the budget|due|Monday"
        self.assertEqual(
            field_scores(broken, row, ["owner", "task", "due"]),
            {"owner": True, "task": True, "due": True},
        )
        spaced = "owner=Cora | task=file the notes | due =Monday"
        row = {"owner": "Cora", "task": "file the notes", "due": "Monday"}
        self.assertTrue(all(field_scores(spaced, row, ["owner", "task", "due"]).values()))
        swallowed = "owner=Eli | task=draft the agenda on Monday"
        row = {"owner": "Eli", "task": "draft the agenda", "due": "Monday"}
        self.assertTrue(all(field_scores(swallowed, row, ["owner", "task", "due"]).values()))

    def test_summarize_splits(self):
        pack = {"task": "command"}
        rows = [
            score_prediction("pythia info m", {"id": "a", "split": "paraphrase", "input": "a", "answer": "pythia info m"}, pack),
            score_prediction("nope", {"id": "b", "split": "new-slot", "input": "b", "answer": "pythia info m"}, pack),
        ]
        summary = summarize(rows, pack)
        self.assertEqual(summary["exact"], 1)
        self.assertEqual(summary["by_split"]["paraphrase"]["exact"], 1)
        self.assertEqual(summary["by_split"]["new-slot"]["exact"], 0)
        self.assertEqual(summary["by_split"]["paraphrase"]["all_fields"], 0)
        self.assertEqual(summary["valid_command"], 1)


if __name__ == "__main__":
    unittest.main()
