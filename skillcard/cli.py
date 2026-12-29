"""Command line for Skillcard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from skillcard.engine import PythiaError, find_pythia, pull_model, pythia_version
from skillcard.packs import list_packs, load_pack
from skillcard.report import render_index
from skillcard.run import run_pack

ROOT = Path(__file__).resolve().parents[1]


def cmd_doctor(args: argparse.Namespace) -> int:
    pythia = find_pythia(args.pythia)
    version = pythia_version(pythia)
    print(f"pythia: {pythia}")
    print(f"version: {version}")
    if "1.3.1" not in version:
        print("note: Skillcard was measured against Pythia 1.3.1")
    packs = list_packs(ROOT)
    print(f"packs: {len(packs)}")
    for pack_dir in packs:
        pack = load_pack(pack_dir)
        print(f"  {pack['name']}: {len(pack['train_rows'])} train, {len(pack['test_rows'])} test")
    return 0


def cmd_list(_: argparse.Namespace) -> int:
    for pack_dir in list_packs(ROOT):
        pack = load_pack(pack_dir)
        print(f"{pack['name']}\t{pack['title']}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    pythia = find_pythia(args.pythia)
    pack_dir = Path(args.pack)
    if not pack_dir.is_dir():
        pack_dir = ROOT / "packs" / args.pack
    out = Path(args.out) if args.out else ROOT / "runs" / pack_dir.name
    result = run_pack(pack_dir, pythia, Path(args.models), out)
    trained = result["trained"]["test"]
    print(
        f"{result['pack']['name']}: held-out exact match "
        f"{result['base']['test']['exact']}/{result['base']['test']['n']} → "
        f"{trained['exact']}/{trained['n']}"
    )
    print(f"report: {out / 'report.html'}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    pythia = find_pythia(args.pythia)
    models = Path(args.models)
    out = Path(args.out) if args.out else ROOT / "results" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for pack_dir in list_packs(ROOT):
        pack = load_pack(pack_dir)
        pull_model(pythia, pack["model"], models)
        result = run_pack(pack_dir, pythia, models, out / pack["name"])
        results.append(result)
    render_index(results, out / "index.html")
    summary = []
    for result in results:
        summary.append(
            {
                "pack": result["pack"]["name"],
                "base_exact": result["base"]["test"]["exact"],
                "trained_exact": result["trained"]["test"]["exact"],
                "n": result["trained"]["test"]["n"],
                "base_completion_loss": result["base"]["completion_loss"]["loss"],
                "trained_completion_loss": result["trained"]["completion_loss"]["loss"],
                "train_seconds": result["train"]["seconds"],
                "base_eval_loss": result["base"]["all_token_eval"]["loss"],
                "trained_eval_loss": result["trained"]["all_token_eval"]["loss"],
            }
        )
        if "all_fields" in result["trained"]["test"]:
            summary[-1]["trained_all_fields"] = result["trained"]["test"]["all_fields"]
            summary[-1]["base_all_fields"] = result["base"]["test"].get("all_fields")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"demo report: {out / 'index.html'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a local skill with Pythia and score held-out answers.")
    parser.add_argument("--pythia", help="path to the pythia binary")
    sub = parser.add_subparsers(dest="cmd", required=True)

    doctor = sub.add_parser("doctor", help="check Pythia and the packs")
    doctor.set_defaults(func=cmd_doctor)

    listed = sub.add_parser("list", help="list skill packs")
    listed.set_defaults(func=cmd_list)

    run = sub.add_parser("run", help="train and score one pack")
    run.add_argument("pack", help="pack folder or pack name")
    run.add_argument("--out", help="output folder")
    run.add_argument("--models", default=str(ROOT / "models"))
    run.set_defaults(func=cmd_run)

    demo = sub.add_parser("demo", help="train and score every pack")
    demo.add_argument("--out", help="output folder")
    demo.add_argument("--models", default=str(ROOT / "models"))
    demo.set_defaults(func=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (PythiaError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
