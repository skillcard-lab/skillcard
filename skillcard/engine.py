"""Call the official Pythia binary. Skillcard does not train or score inside another engine."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path


class PythiaError(RuntimeError):
    pass


def find_pythia(explicit: str | None = None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("PYTHIA_BIN")
    if env:
        candidates.append(Path(env))
    which = shutil.which("pythia")
    if which:
        candidates.append(Path(which))
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise PythiaError(
        "pythia not found. Install Pythia 1.3.1 and put it on PATH, or set PYTHIA_BIN."
    )


def run_pythia(pythia: Path, args: list[str], cwd: Path | None = None, timeout: int | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [str(pythia), *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise PythiaError(f"pythia {' '.join(args)} failed ({proc.returncode}): {detail[-800:]}")
    return proc


def pythia_version(pythia: Path) -> str:
    proc = run_pythia(pythia, ["--version"])
    return (proc.stdout or proc.stderr).strip()


def pull_model(pythia: Path, model_id: str, models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    local = models_dir / model_id.replace("/", "--")
    if (local / "config.json").is_file() and (local / "model.safetensors").is_file():
        return local
    run_pythia(pythia, ["pull", model_id, "--dir", str(models_dir)], timeout=600)
    if not (local / "config.json").is_file():
        raise PythiaError(f"pull finished but {local} is missing config.json")
    return local


def train(pythia: Path, model_dir: Path, data: Path, out: Path, recipe: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    args = [
        "train",
        str(model_dir),
        str(data),
        "--lora",
        str(recipe["lora"]),
        "--steps",
        str(recipe["steps"]),
        "--seq",
        str(recipe["seq"]),
        "--batch",
        str(recipe["batch"]),
        "--lr",
        str(recipe["lr"]),
        "--warmup",
        str(recipe["warmup"]),
        "--eval-every",
        str(recipe["eval_every"]),
        "--val",
        str(recipe["val"]),
        "--seed",
        str(recipe["seed"]),
        "--out",
        str(out),
    ]
    started = time.time()
    proc = subprocess.Popen(
        [str(pythia), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stderr_chunks: list[str] = []
    assert proc.stderr is not None
    for line in proc.stderr:
        stderr_chunks.append(line)
        print(line, end="", flush=True)
    stdout = proc.stdout.read() if proc.stdout else ""
    code = proc.wait()
    elapsed = time.time() - started
    stderr = "".join(stderr_chunks)
    log_path = out / "train_log.json"
    if code != 0 or not log_path.is_file():
        detail = (stderr or stdout or "").strip()
        raise PythiaError(f"train failed ({code}): {detail[-1200:]}")
    log = json.loads(log_path.read_text())
    return {
        "seconds": elapsed,
        "stdout": stdout,
        "stderr": stderr,
        "log": log,
        "adapter": str(out),
    }


def generate(pythia: Path, model_dir: Path, prompt: str, recipe: dict, adapter: Path | None = None) -> str:
    args = [
        "generate",
        str(model_dir),
        "--chat",
        "--temp",
        str(recipe["temp"]),
        "--max",
        str(recipe["max_tokens"]),
        "--seed",
        str(recipe["seed"]),
        "--prompt",
        prompt,
    ]
    if adapter is not None:
        args.extend(["--adapter", str(adapter)])
    proc = run_pythia(pythia, args, timeout=180)
    return proc.stdout


def eval_all_tokens(pythia: Path, model_dir: Path, text_file: Path, adapter: Path | None = None) -> dict:
    args = ["eval", str(model_dir), str(text_file)]
    if adapter is not None:
        args.extend(["--adapter", str(adapter)])
    proc = run_pythia(pythia, args, timeout=300)
    line = proc.stdout.strip().splitlines()[-1]
    # "47 tokens · loss 5.7247 · perplexity 306.35"
    parts = line.replace("·", " ").split()
    try:
        tokens = int(parts[0])
        loss = float(parts[parts.index("loss") + 1])
        ppl = float(parts[parts.index("perplexity") + 1])
    except (ValueError, IndexError) as exc:
        raise PythiaError(f"could not parse eval output: {line}") from exc
    return {"tokens": tokens, "loss": loss, "perplexity": ppl, "raw": line}


def completion_loss(pythia: Path, model_dir: Path, prompt: str, answer: str, work: Path, adapter: Path | None = None) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    msg_path = work / "messages.json"
    msg_path.write_text(json.dumps(messages))
    encoded = run_pythia(
        pythia,
        ["dbg-chat-encode", str(model_dir), "--messages", str(msg_path)],
        timeout=60,
    )
    payload = json.loads(encoded.stdout)
    ids = payload["ids"]
    mask = payload["mask"]
    if len(ids) < 2:
        raise PythiaError("encoded conversation is too short")
    targets = []
    for i in range(len(ids) - 1):
        targets.append(ids[i + 1] if mask[i + 1] else -1)
    loss_path = work / "loss.json"
    loss_path.write_text(json.dumps({"b": 1, "t": len(ids) - 1, "ids": ids[:-1], "tgt": targets}))
    args = ["dbg-loss", str(model_dir), "--ids", str(loss_path)]
    if adapter is not None:
        args.extend(["--adapter", str(adapter)])
    proc = run_pythia(pythia, args, timeout=180)
    line = proc.stdout.strip().splitlines()[-1]
    data = json.loads(line)
    return {"loss": float(data["loss"]), "count": int(data["count"])}


def weighted_loss(parts: list[dict]) -> dict:
    total = sum(part["count"] for part in parts)
    if total == 0:
        return {"loss": None, "tokens": 0}
    loss = sum(part["loss"] * part["count"] for part in parts) / total
    return {"loss": loss, "tokens": total}
