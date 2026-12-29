"""Train one pack with Pythia and score the held-out answers."""

from __future__ import annotations

import json
import random
from pathlib import Path

from skillcard.engine import (
    completion_loss,
    eval_all_tokens,
    generate,
    pull_model,
    pythia_version,
    train,
    weighted_loss,
)
from skillcard.packs import chat_jsonl, load_pack
from skillcard.report import write_reports
from skillcard.score import score_prediction, summarize


def _sample_train(rows: list[dict], k: int, seed: int) -> list[dict]:
    if len(rows) <= k:
        return list(rows)
    rng = random.Random(seed)
    return rng.sample(rows, k)


def _score_rows(pythia, model_dir, rows, pack, adapter, label: str) -> tuple[list[dict], list[str]]:
    scored = []
    raw = []
    for i, row in enumerate(rows, 1):
        print(f"  {label} {i}/{len(rows)}", flush=True)
        text = generate(pythia, model_dir, row["prompt"], pack["generate"], adapter)
        raw.append(text)
        scored.append(score_prediction(text, row, pack))
    return scored, raw


def _completion_losses(pythia, model_dir, rows, work: Path, adapter) -> dict:
    parts = []
    for i, row in enumerate(rows, 1):
        print(f"  completion loss {i}/{len(rows)}", flush=True)
        parts.append(
            completion_loss(
                pythia,
                model_dir,
                row["prompt"],
                row["answer"],
                work / f"loss-{i}",
                adapter,
            )
        )
    return weighted_loss(parts)


def _write_eval_text(rows: list[dict], path: Path) -> None:
    # A plain text rendering of the held-out conversations, for pythia eval.
    blocks = []
    for row in rows:
        blocks.append(row["prompt"] + "\n" + row["answer"])
    path.write_text("\n\n".join(blocks) + "\n")


def run_pack(
    pack_dir: Path,
    pythia: Path,
    models_dir: Path,
    out: Path,
    train_sample: int = 12,
) -> dict:
    pack = load_pack(pack_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = pull_model(pythia, pack["model"], models_dir)
    version = pythia_version(pythia)

    chat_path = out / "train.chat.jsonl"
    chat_path.write_text(chat_jsonl(pack["train_rows"]))
    print(f"training {pack['name']} with {version}", flush=True)
    trained = train(pythia, model_dir, chat_path, out / "adapter", pack["train"])
    (out / "train.stderr.txt").write_text(trained["stderr"])

    adapter = out / "adapter"
    test_rows = pack["test_rows"]
    print("scoring held-out answers", flush=True)
    base_scores, base_raw = _score_rows(pythia, model_dir, test_rows, pack, None, "base")
    trained_scores, trained_raw = _score_rows(pythia, model_dir, test_rows, pack, adapter, "trained")

    sample = _sample_train(pack["train_rows"], train_sample, pack["train"]["seed"])
    print("scoring a sample of training requests", flush=True)
    train_scores, _ = _score_rows(pythia, model_dir, sample, pack, adapter, "train-sample")

    eval_text = out / "test.eval.txt"
    _write_eval_text(test_rows, eval_text)
    print("measuring completion loss and pythia eval", flush=True)
    base_completion = _completion_losses(pythia, model_dir, test_rows, out / "loss-base", None)
    trained_completion = _completion_losses(pythia, model_dir, test_rows, out / "loss-trained", adapter)
    base_eval = eval_all_tokens(pythia, model_dir, eval_text, None)
    trained_eval = eval_all_tokens(pythia, model_dir, eval_text, adapter)

    examples = []
    for row, base_text, trained_text, base_score, trained_score in zip(
        test_rows, base_raw, trained_raw, base_scores, trained_scores
    ):
        examples.append(
            {
                "split": row["split"],
                "input": row["input"],
                "expected": row["answer"],
                "base": base_score["predicted"],
                "trained": trained_score["predicted"],
                "base_exact": base_score["exact"],
                "trained_exact": trained_score["exact"],
                "trained_all_fields": trained_score.get("all_fields"),
            }
        )

    result = {
        "skillcard": "1.0.0",
        "pythia_version": version,
        "pythia_bin": str(pythia),
        "model_id": pack["model"],
        "model_dir": str(model_dir),
        "pack": {
            "name": pack["name"],
            "title": pack["title"],
            "summary": pack.get("summary", ""),
            "task": pack["task"],
            "train_examples": len(pack["train_rows"]),
            "test_examples": len(pack["test_rows"]),
            "recipe": pack["train"],
        },
        "train": {
            "seconds": trained["seconds"],
            "base_val": trained["log"].get("base_val"),
            "best_val": trained["log"].get("best_val"),
            "log": trained["log"],
            "adapter": str(adapter),
        },
        "base": {
            "test": summarize(base_scores, pack),
            "completion_loss": base_completion,
            "all_token_eval": base_eval,
            "scores": base_scores,
        },
        "trained": {
            "test": summarize(trained_scores, pack),
            "train_sample": summarize(train_scores, pack),
            "completion_loss": trained_completion,
            "all_token_eval": trained_eval,
            "scores": trained_scores,
        },
        "examples": examples,
    }
    write_reports(result, out)
    (out / "scores.json").write_text(
        json.dumps({"base": base_scores, "trained": trained_scores, "train_sample": train_scores}, indent=2)
        + "\n"
    )
    return result
