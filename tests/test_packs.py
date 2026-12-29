import json
import tempfile
import unittest
from pathlib import Path

from skillcard.packs import chat_jsonl, list_packs, load_pack

ROOT = Path(__file__).resolve().parents[1]


class PackTests(unittest.TestCase):
    def test_shipped_packs_load_and_do_not_leak(self):
        packs = list_packs(ROOT)
        self.assertGreaterEqual(len(packs), 2)
        for pack_dir in packs:
            pack = load_pack(pack_dir)
            train_inputs = {row["input"] for row in pack["train_rows"]}
            for row in pack["test_rows"]:
                self.assertNotIn(row["input"], train_inputs)
                self.assertTrue(row["prompt"])
                self.assertTrue(row["answer"])

    def test_chat_jsonl_is_messages(self):
        pack = load_pack(ROOT / "packs" / "pythia-commands")
        line = chat_jsonl(pack["train_rows"][:1]).splitlines()[0]
        data = json.loads(line)
        self.assertEqual(data["messages"][0]["role"], "user")
        self.assertEqual(data["messages"][1]["role"], "assistant")
        self.assertEqual(data["messages"][1]["content"], pack["train_rows"][0]["answer"])

    def test_leak_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "pack.json").write_text(
                json.dumps(
                    {
                        "name": "x",
                        "title": "x",
                        "model": "m",
                        "task": "command",
                        "train": {},
                        "generate": {},
                    }
                )
            )
            row = {"id": "1", "split": "train", "input": "same", "prompt": "p", "answer": "a"}
            (path / "train.jsonl").write_text(json.dumps(row) + "\n")
            leaked = dict(row)
            leaked["split"] = "test"
            (path / "test.jsonl").write_text(json.dumps(leaked) + "\n")
            with self.assertRaises(ValueError):
                load_pack(path)


if __name__ == "__main__":
    unittest.main()
