#!/usr/bin/env python3
"""Write the frozen skill packs. The JSONL files are the source of truth for training."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"

COMMAND_INSTRUCTION = (
    "Write one pythia command and nothing else. Request: {request}"
)
NOTE_INSTRUCTION = (
    "Extract the owner, task, and due day. "
    "Reply with owner=NAME | task=TASK | due=DAY and nothing else. Note: {note}"
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows))


def command_answer(kind: str, **slots: str) -> str:
    if kind == "train":
        return f"pythia train {MODEL} {slots['file']} --steps {slots['steps']}"
    if kind == "eval":
        return f"pythia eval {MODEL} {slots['file']}"
    if kind == "info":
        return f"pythia info {MODEL}"
    if kind == "bench":
        return f"pythia bench {MODEL}"
    if kind == "tokenize":
        return f"pythia tokenize {MODEL} --text {slots['text']}"
    if kind == "generate":
        return f"pythia generate {MODEL} --prompt {slots['text']} --temp 0"
    raise ValueError(kind)


def command_row(request: str, kind: str, split: str, **slots: str) -> dict:
    return {
        "id": f"{kind}:{request}",
        "split": split,
        "input": request,
        "prompt": COMMAND_INSTRUCTION.format(request=request),
        "answer": command_answer(kind, **slots),
        "kind": kind,
    }


def build_commands() -> None:
    files = ["notes.txt", "poems.txt", "diary.txt", "letters.txt", "draft.txt", "ideas.txt"]
    steps = ["20", "40", "60", "80"]
    train: list[dict] = []

    train_phrasings = [
        "train {file} for {steps} steps",
        "fine-tune on {file} for {steps} steps",
        "learn from {file} in {steps} steps",
    ]
    for file in files:
        for step in steps:
            phrase = train_phrasings[(len(train) + len(file) + int(step)) % len(train_phrasings)]
            train.append(command_row(phrase.format(file=file, steps=step), "train", "train", file=file, steps=step))

    for file in files:
        train.append(command_row(f"evaluate {file}", "eval", "train", file=file))
        train.append(command_row(f"score {file}", "eval", "train", file=file))

    train.append(command_row("show model info", "info", "train"))
    train.append(command_row("describe the model", "info", "train"))
    train.append(command_row("benchmark the model", "bench", "train"))
    train.append(command_row("measure training speed", "bench", "train"))

    for word in ["river", "stone", "maple", "cloud", "ember", "pearl"]:
        train.append(command_row(f"tokenize {word}", "tokenize", "train", text=word))
        train.append(command_row(f"count tokens in {word}", "tokenize", "train", text=word))

    for word in ["hello", "thanks", "start", "ready"]:
        train.append(command_row(f"generate from {word}", "generate", "train", text=word))

    test = [
        command_row("please train notes.txt for 40 steps", "train", "paraphrase", file="notes.txt", steps="40"),
        command_row("could you evaluate poems.txt", "eval", "paraphrase", file="poems.txt"),
        command_row("I want the model info", "info", "paraphrase"),
        command_row("please benchmark the model", "bench", "paraphrase"),
        command_row("please tokenize river", "tokenize", "paraphrase", text="river"),
        command_row("please generate from hello", "generate", "paraphrase", text="hello"),
        command_row("train journal.txt for 40 steps", "train", "new-slot", file="journal.txt", steps="40"),
        command_row("train notes.txt for 30 steps", "train", "new-slot", file="notes.txt", steps="30"),
        command_row("train memo.txt for 70 steps", "train", "new-slot", file="memo.txt", steps="70"),
        command_row("evaluate journal.txt", "eval", "new-slot", file="journal.txt"),
        command_row("tokenize velvet", "tokenize", "new-slot", text="velvet"),
        command_row("generate from forest", "generate", "new-slot", text="forest"),
        command_row("fine-tune on memo.txt for 30 steps", "train", "new-slot", file="memo.txt", steps="30"),
        command_row("score memo.txt", "eval", "paraphrase", file="memo.txt"),
    ]
    # "score memo.txt" uses a seen verb with an unseen file: keep it in new-slot.
    test[-1]["split"] = "new-slot"

    pack = {
        "name": "pythia-commands",
        "title": "Turn a request into one Pythia command",
        "summary": "A local model learns to write a valid pythia command from a short request.",
        "model": MODEL,
        "task": "command",
        "instruction": COMMAND_INSTRUCTION,
        "train": {
            "lora": 8,
            "steps": 100,
            "seq": 128,
            "batch": 2,
            "lr": 3e-4,
            "warmup": 8,
            "eval_every": 25,
            "val": 0.15,
            "seed": 1,
        },
        "generate": {"max_tokens": 48, "temp": 0, "seed": 0},
    }
    out = ROOT / "packs" / "pythia-commands"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pack.json").write_text(json.dumps(pack, indent=2) + "\n")
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "test.jsonl", test)


def note_answer(owner: str, task: str, due: str) -> str:
    return f"owner={owner} | task={task} | due={due}"


def note_text(template: str, owner: str, task: str, due: str) -> str:
    return template.format(owner=owner, task=task, due=due)


def note_row(note: str, owner: str, task: str, due: str, split: str) -> dict:
    return {
        "id": note,
        "split": split,
        "input": note,
        "prompt": NOTE_INSTRUCTION.format(note=note),
        "answer": note_answer(owner, task, due),
        "owner": owner,
        "task": task,
        "due": due,
    }


def build_notes() -> None:
    templates = [
        "Ask {owner} to {task} by {due}.",
        "Tell {owner} to {task} before {due}.",
        "{owner} should {task} by {due}.",
        "Have {owner} {task} on {due}.",
        "{owner} needs to {task} by {due}.",
    ]
    owners = ["Ada", "Ben", "Cora", "Drew", "Eli", "Fay"]
    tasks = [
        "send the budget",
        "book the room",
        "update the slides",
        "call the shop",
        "file the notes",
        "pack the samples",
        "draft the agenda",
        "check the list",
    ]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

    train: list[dict] = []
    # 48 training notes: each owner appears with several tasks and days.
    for i in range(48):
        owner = owners[i % len(owners)]
        task = tasks[i % len(tasks)]
        due = days[i % len(days)]
        template = templates[i % len(templates)]
        note = note_text(template, owner, task, due)
        train.append(note_row(note, owner, task, due, "train"))

    test = [
        note_row("Please ask Ada to send the budget by Monday.", "Ada", "send the budget", "Monday", "paraphrase"),
        note_row("Could you tell Ben to book the room before Tuesday?", "Ben", "book the room", "Tuesday", "paraphrase"),
        note_row("Cora ought to update the slides by Wednesday.", "Cora", "update the slides", "Wednesday", "paraphrase"),
        note_row("Ask Drew to call the shop by Thursday.", "Drew", "call the shop", "Thursday", "seen-combo"),
        note_row("Fay should pack the samples by Friday.", "Fay", "pack the samples", "Friday", "seen-combo"),
        note_row("Have Eli draft the agenda on Monday.", "Eli", "draft the agenda", "Monday", "seen-combo"),
        note_row("Ada needs to book the room by Friday.", "Ada", "book the room", "Friday", "new-combo"),
        note_row("Tell Ben to draft the agenda before Thursday.", "Ben", "draft the agenda", "Thursday", "new-combo"),
        note_row("Cora should file the notes by Monday.", "Cora", "file the notes", "Monday", "new-combo"),
        note_row("Have Drew check the list on Tuesday.", "Drew", "check the list", "Tuesday", "new-combo"),
        note_row("Ask Gus to send the budget by Wednesday.", "Gus", "send the budget", "Wednesday", "new-name"),
        note_row("Hal needs to pack the samples by Thursday.", "Hal", "pack the samples", "Thursday", "new-name"),
        note_row("Tell Gus to book the room before Friday.", "Gus", "book the room", "Friday", "new-name"),
        note_row("Please have Hal update the slides on Monday.", "Hal", "update the slides", "Monday", "new-name"),
    ]

    pack = {
        "name": "note-actions",
        "title": "Pull an action out of a private note",
        "summary": "A local model learns to turn a short note into owner, task, and due day. The notes never leave the machine.",
        "model": MODEL,
        "task": "fields",
        "fields": ["owner", "task", "due"],
        "instruction": NOTE_INSTRUCTION,
        "train": {
            "lora": 8,
            "steps": 100,
            "seq": 128,
            "batch": 2,
            "lr": 3e-4,
            "warmup": 8,
            "eval_every": 25,
            "val": 0.15,
            "seed": 1,
        },
        "generate": {"max_tokens": 40, "temp": 0, "seed": 0},
    }
    out = ROOT / "packs" / "note-actions"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pack.json").write_text(json.dumps(pack, indent=2) + "\n")
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "test.jsonl", test)


def main() -> None:
    build_commands()
    build_notes()
    print("wrote packs/pythia-commands and packs/note-actions")


if __name__ == "__main__":
    main()
