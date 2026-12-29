#!/usr/bin/env python3
"""Rebuild scores and reports from saved model answers. Does not retrain."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from skillcard.packs import load_pack
from skillcard.report import render_index, write_reports
from skillcard.score import score_prediction, summarize


def rescore_run(run_dir: Path) -> dict:
    report = json.loads((run_dir / "report.json").read_text())
    pack = load_pack(ROOT / "packs" / report["pack"]["name"])
    saved = json.loads((run_dir / "scores.json").read_text())

    def redo(rows: list[dict], source_rows: list[dict]) -> list[dict]:
        by_id = {row["id"]: row for row in source_rows}
        rescored = []
        for row in rows:
            source = by_id[row["id"]]
            rescored.append(score_prediction(row["predicted"], source, pack))
        return rescored

    base_scores = redo(saved["base"], pack["test_rows"])
    trained_scores = redo(saved["trained"], pack["test_rows"])
    train_scores = redo(saved["train_sample"], pack["train_rows"])

    report["base"]["test"] = summarize(base_scores, pack)
    report["base"]["scores"] = base_scores
    report["trained"]["test"] = summarize(trained_scores, pack)
    report["trained"]["train_sample"] = summarize(train_scores, pack)
    report["trained"]["scores"] = trained_scores

    examples = []
    for source, base_score, trained_score in zip(pack["test_rows"], base_scores, trained_scores):
        examples.append(
            {
                "split": source["split"],
                "input": source["input"],
                "expected": source["answer"],
                "base": base_score["predicted"],
                "trained": trained_score["predicted"],
                "base_exact": base_score["exact"],
                "trained_exact": trained_score["exact"],
                "trained_all_fields": trained_score.get("all_fields"),
            }
        )
    report["examples"] = examples
    write_reports(report, run_dir)
    (run_dir / "scores.json").write_text(
        json.dumps(
            {"base": base_scores, "trained": trained_scores, "train_sample": train_scores},
            indent=2,
        )
        + "\n"
    )
    return report


def main() -> None:
    demo = ROOT / "results" / "demo"
    reports = []
    for run_dir in sorted(p for p in demo.iterdir() if (p / "report.json").is_file()):
        reports.append(rescore_run(run_dir))
        trained = reports[-1]["trained"]["test"]
        extra = ""
        if "all_fields" in trained:
            extra = f", fields {trained['all_fields']}/{trained['n']}"
        print(f"{reports[-1]['pack']['name']}: exact {trained['exact']}/{trained['n']}{extra}")
    render_index(reports, demo / "index.html")
    summary = []
    for report in reports:
        item = {
            "pack": report["pack"]["name"],
            "base_exact": report["base"]["test"]["exact"],
            "trained_exact": report["trained"]["test"]["exact"],
            "n": report["trained"]["test"]["n"],
            "base_completion_loss": report["base"]["completion_loss"]["loss"],
            "trained_completion_loss": report["trained"]["completion_loss"]["loss"],
            "base_eval_loss": report["base"]["all_token_eval"]["loss"],
            "trained_eval_loss": report["trained"]["all_token_eval"]["loss"],
            "train_seconds": report["train"]["seconds"],
            "trainer_val_before": report["train"]["base_val"],
            "trainer_val_after": report["train"]["best_val"],
        }
        if "all_fields" in report["trained"]["test"]:
            item["trained_all_fields"] = report["trained"]["test"]["all_fields"]
            item["base_all_fields"] = report["base"]["test"].get("all_fields")
        summary.append(item)
    (demo / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
