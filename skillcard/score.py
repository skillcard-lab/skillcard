"""Score model answers. Exact match is the headline number."""

from __future__ import annotations

import re
import shlex


KNOWN_COMMANDS = {
    "train",
    "eval",
    "info",
    "bench",
    "tokenize",
    "generate",
    "chat",
    "export",
    "pull",
}


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").strip()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text


def first_line(text: str) -> str:
    text = normalize(text)
    return text.split("\n", 1)[0].strip()


def exact_match(predicted: str, expected: str) -> bool:
    return first_line(predicted) == normalize(expected)


DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def parse_fields(text: str) -> dict[str, str]:
    """Read owner, task, and due from a model line, including broken separators.

    The trained model often writes the right values with the wrong punctuation
    (`due|Monday`, `due =Monday`). Field accuracy uses this parser. Exact match
    still requires the canonical line.
    """
    line = first_line(text)
    found: dict[str, str] = {}
    owner = re.search(r"\bowner\b\s*[=:]?\s*([A-Za-z]+)", line)
    if owner:
        found["owner"] = owner.group(1)
    for day in DAYS:
        if re.search(rf"\b{day}\b", line):
            found["due"] = day
            break
    task = re.search(r"\btask\b\s*[=:]?\s*(.*)$", line)
    if task:
        value = re.split(r"\bdue\b", task.group(1), maxsplit=1)[0]
        value = value.strip(" |=:-")
        value = re.sub(
            r"\s+(?:on|by|before)\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\.?$",
            "",
            value,
        ).strip(" |=:-")
        if value:
            found["task"] = value
    if found:
        return found
    for part in line.split("|"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        found[key.strip()] = value.strip()
    return found


def field_scores(predicted: str, row: dict, fields: list[str]) -> dict[str, bool]:
    parsed = parse_fields(predicted)
    return {field: parsed.get(field) == row.get(field) for field in fields}


def command_is_valid(predicted: str) -> bool:
    line = first_line(predicted)
    try:
        parts = shlex.split(line)
    except ValueError:
        return False
    return len(parts) >= 2 and parts[0] == "pythia" and parts[1] in KNOWN_COMMANDS


def score_prediction(predicted: str, row: dict, pack: dict) -> dict:
    expected = row["answer"]
    result = {
        "id": row["id"],
        "split": row["split"],
        "input": row["input"],
        "expected": expected,
        "predicted": first_line(predicted),
        "exact": exact_match(predicted, expected),
    }
    if pack["task"] == "command":
        result["valid_command"] = command_is_valid(predicted)
    if pack["task"] == "fields":
        fields = pack.get("fields") or []
        per_field = field_scores(predicted, row, fields)
        result["fields"] = per_field
        result["field_accuracy"] = (
            sum(per_field.values()) / len(per_field) if per_field else 0.0
        )
        result["all_fields"] = bool(per_field) and all(per_field.values())
    return result


def summarize(scores: list[dict], pack: dict) -> dict:
    n = len(scores)
    exact = sum(1 for row in scores if row["exact"])
    summary = {
        "n": n,
        "exact": exact,
        "exact_rate": (exact / n) if n else 0.0,
    }
    if pack["task"] == "command":
        valid = sum(1 for row in scores if row.get("valid_command"))
        summary["valid_command"] = valid
        summary["valid_command_rate"] = (valid / n) if n else 0.0
    if pack["task"] == "fields":
        if n:
            summary["field_accuracy"] = sum(row.get("field_accuracy", 0.0) for row in scores) / n
        else:
            summary["field_accuracy"] = 0.0
        summary["all_fields"] = sum(1 for row in scores if row.get("all_fields"))
        summary["all_fields_rate"] = (summary["all_fields"] / n) if n else 0.0
    by_split: dict[str, dict] = {}
    for row in scores:
        bucket = by_split.setdefault(row["split"], {"n": 0, "exact": 0, "all_fields": 0})
        bucket["n"] += 1
        bucket["exact"] += int(row["exact"])
        bucket["all_fields"] += int(bool(row.get("all_fields")))
    for bucket in by_split.values():
        bucket["exact_rate"] = bucket["exact"] / bucket["n"] if bucket["n"] else 0.0
        bucket["all_fields_rate"] = bucket["all_fields"] / bucket["n"] if bucket["n"] else 0.0
    summary["by_split"] = by_split
    return summary
