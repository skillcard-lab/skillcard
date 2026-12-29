"""Load and check a skill pack."""

from __future__ import annotations

import json
from pathlib import Path


REQUIRED_PACK = ("name", "title", "model", "task", "train", "generate")
REQUIRED_ROW = ("id", "split", "input", "prompt", "answer")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        missing = [key for key in REQUIRED_ROW if key not in row]
        if missing:
            raise ValueError(f"{path}:{line_no}: missing {', '.join(missing)}")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no examples")
    return rows


def load_pack(path: Path) -> dict:
    path = path.resolve()
    pack_path = path / "pack.json"
    if not pack_path.is_file():
        raise FileNotFoundError(f"no pack.json in {path}")
    pack = json.loads(pack_path.read_text())
    missing = [key for key in REQUIRED_PACK if key not in pack]
    if missing:
        raise ValueError(f"{pack_path}: missing {', '.join(missing)}")
    if pack["task"] not in {"command", "fields"}:
        raise ValueError(f"{pack_path}: task must be command or fields")
    train = read_jsonl(path / "train.jsonl")
    test = read_jsonl(path / "test.jsonl")
    train_inputs = {row["input"] for row in train}
    leaked = [row["input"] for row in test if row["input"] in train_inputs]
    if leaked:
        raise ValueError(f"{path}: test inputs also appear in train: {leaked[:3]}")
    train_ids = [row["id"] for row in train]
    test_ids = [row["id"] for row in test]
    if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids):
        raise ValueError(f"{path}: duplicate example ids")
    pack["path"] = str(path)
    pack["train_rows"] = train
    pack["test_rows"] = test
    return pack


def chat_jsonl(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        lines.append(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": row["answer"]},
                    ]
                },
                ensure_ascii=True,
            )
        )
    return "\n".join(lines) + "\n"


def list_packs(root: Path) -> list[Path]:
    packs = root / "packs"
    if not packs.is_dir():
        return []
    return sorted(p for p in packs.iterdir() if (p / "pack.json").is_file())
