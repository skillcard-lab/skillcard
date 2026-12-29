"""Write a JSON card, a Markdown card, and a self-contained HTML report."""

from __future__ import annotations

import html
import json
from pathlib import Path


def pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def fmt_loss(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def write_reports(result: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "card.md").write_text(render_markdown(result))
    (out / "report.html").write_text(render_html(result))


def render_markdown(result: dict) -> str:
    pack = result["pack"]
    base = result["base"]["test"]
    trained = result["trained"]["test"]
    lines = [
        f"# {pack['title']}",
        "",
        f"Pack `{pack['name']}` · {result['pythia_version']} · {result['model_id']}",
        "",
        "## Held-out answers",
        "",
        "| | Exact match |",
        "|---|---|",
        f"| Base model | {base['exact']}/{base['n']} ({pct(base['exact_rate'])}) |",
        f"| After LoRA | {trained['exact']}/{trained['n']} ({pct(trained['exact_rate'])}) |",
        "",
    ]
    if "all_fields" in trained:
        lines += [
            "## Held-out fields",
            "",
            f"All three fields correct: {trained['all_fields']}/{trained['n']} ({pct(trained['all_fields_rate'])}).",
            "This counts the owner, task, and day even when the model breaks the punctuation.",
            "",
        ]
    lines += [
        "## Loss on the held-out answers",
        "",
        "Completion loss counts only the assistant tokens. `pythia eval` counts every token in a text file, including the prompt.",
        "",
        "| | Completion loss | `pythia eval` loss |",
        "|---|---|---|",
        f"| Base model | {fmt_loss(result['base']['completion_loss']['loss'])} | {fmt_loss(result['base']['all_token_eval']['loss'])} |",
        f"| After LoRA | {fmt_loss(result['trained']['completion_loss']['loss'])} | {fmt_loss(result['trained']['all_token_eval']['loss'])} |",
        "",
        f"Trainer held-out loss: {fmt_loss(result['train']['base_val'])} → {fmt_loss(result['train']['best_val'])}.",
        f"Training took {result['train']['seconds']:.1f}s.",
        "",
        "## Splits",
        "",
    ]
    for split, bucket in trained["by_split"].items():
        extra = ""
        if "all_fields" in trained:
            extra = f", fields {bucket.get('all_fields', 0)}/{bucket['n']}"
        lines.append(f"- {split}: exact {bucket['exact']}/{bucket['n']} ({pct(bucket['exact_rate'])}){extra}")
    lines += ["", "## Examples", ""]
    for row in result["examples"][:8]:
        lines.append(f"- `{row['input']}`")
        lines.append(f"  - base: `{row['base']}`")
        lines.append(f"  - trained: `{row['trained']}`")
        lines.append(f"  - expected: `{row['expected']}`")
    lines.append("")
    return "\n".join(lines)


def _curve_svg(log: list[dict]) -> str:
    points = [(item["step"], item["val"]) for item in log if "val" in item]
    if len(points) < 2:
        return ""
    width, height, pad = 640, 180, 28
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x == min_x:
        max_x += 1
    if max_y == min_y:
        max_y += 1e-6

    def xy(step: float, val: float) -> tuple[float, float]:
        x = pad + (step - min_x) / (max_x - min_x) * (width - 2 * pad)
        y = height - pad - (val - min_y) / (max_y - min_y) * (height - 2 * pad)
        return x, y

    coords = " ".join(f"{xy(s, v)[0]:.1f},{xy(s, v)[1]:.1f}" for s, v in points)
    dots = "".join(
        f'<circle cx="{xy(s, v)[0]:.1f}" cy="{xy(s, v)[1]:.1f}" r="3.5" fill="#ff4f00"/>'
        for s, v in points
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Held-out loss during training">'
        f'<polyline fill="none" stroke="#ff4f00" stroke-width="2.5" points="{coords}"/>'
        f"{dots}"
        f'<text x="{pad}" y="16" fill="#b9b3a8" font-size="12">held-out loss {max_y:.2f}</text>'
        f'<text x="{pad}" y="{height - 8}" fill="#b9b3a8" font-size="12">step {int(min_x)}</text>'
        f'<text x="{width - pad - 48}" y="{height - 8}" fill="#b9b3a8" font-size="12">step {int(max_x)}</text>'
        f"</svg>"
    )


def render_html(result: dict) -> str:
    pack = result["pack"]
    base = result["base"]["test"]
    trained = result["trained"]["test"]
    rows = []
    for row in result["examples"]:
        good = row["trained_exact"] or row.get("trained_all_fields") is True
        mark = "ok" if good else "miss"
        rows.append(
            "<tr>"
            f"<td>{html.escape(row['split'])}</td>"
            f"<td>{html.escape(row['input'])}</td>"
            f"<td><code>{html.escape(row['base'])}</code></td>"
            f"<td class='{mark}'><code>{html.escape(row['trained'])}</code></td>"
            f"<td><code>{html.escape(row['expected'])}</code></td>"
            "</tr>"
        )
    split_bits = []
    for split, bucket in trained["by_split"].items():
        split_bits.append(
            f"<li><b>{html.escape(split)}</b> exact {bucket['exact']}/{bucket['n']} ({pct(bucket['exact_rate'])})"
            + (f", fields {bucket.get('all_fields', 0)}/{bucket['n']}" if "all_fields" in trained else "")
            + "</li>"
        )
    curve = _curve_svg(result["train"]["log"].get("log", []))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(pack['title'])} · Skillcard</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; font: 16px/1.45 "Iowan Old Style", "Palatino Linotype", Palatino, serif; background: #141311; color: #f3efe6; }}
  main {{ max-width: 1080px; margin: 0 auto; padding: 36px 22px 64px; }}
  h1 {{ font-size: 34px; line-height: 1.15; margin: 0 0 8px; }}
  h2 {{ font-size: 20px; margin: 32px 0 10px; }}
  p, li {{ color: #d9d2c5; }}
  .kicker {{ color: #ff4f00; letter-spacing: 0.08em; text-transform: uppercase; font: 12px/1.2 ui-sans-serif, system-ui, sans-serif; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 22px; }}
  .card {{ background: #1e1c19; border: 1px solid #34302a; border-radius: 14px; padding: 14px 14px 12px; }}
  .card b {{ display: block; font: 28px/1.1 ui-sans-serif, system-ui, sans-serif; margin-top: 6px; }}
  .card span {{ color: #b9b3a8; font: 12px/1.3 ui-sans-serif, system-ui, sans-serif; }}
  table {{ width: 100%; border-collapse: collapse; font: 13px/1.35 ui-sans-serif, system-ui, sans-serif; }}
  th, td {{ text-align: left; vertical-align: top; padding: 8px 8px; border-bottom: 1px solid #34302a; }}
  th {{ color: #b9b3a8; font-weight: 600; }}
  code {{ font: 12px/1.35 ui-monospace, SFMono-Regular, Menlo, monospace; color: #f3efe6; white-space: pre-wrap; }}
  td.ok code {{ color: #b7e0b0; }}
  td.miss code {{ color: #f0b4a0; }}
  svg {{ width: 100%; height: auto; background: #1e1c19; border-radius: 14px; }}
  .note {{ font-size: 14px; }}
  @media (max-width: 800px) {{ .grid {{ grid-template-columns: 1fr 1fr; }} }}
</style>
</head>
<body>
<main>
  <div class="kicker">Skillcard · local training with Pythia</div>
  <h1>{html.escape(pack['title'])}</h1>
  <p>{html.escape(pack.get('summary', ''))}</p>
  <p class="note">{html.escape(result['pythia_version'])} · {html.escape(result['model_id'])} · pack {html.escape(pack['name'])}</p>
  <div class="grid">
    <div class="card"><span>Base exact match</span><b>{base['exact']}/{base['n']}</b></div>
    <div class="card"><span>Trained exact match</span><b>{trained['exact']}/{trained['n']}</b></div>
    <div class="card"><span>{'All fields correct' if 'all_fields' in trained else 'Completion loss'}</span><b>{(str(trained['all_fields']) + '/' + str(trained['n'])) if 'all_fields' in trained else fmt_loss(result['trained']['completion_loss']['loss'])}</b></div>
    <div class="card"><span>Train time</span><b>{result['train']['seconds']:.0f}s</b></div>
  </div>
  <h2>Held-out loss while training</h2>
  <p class="note">Pythia keeps the checkpoint with the best held-out loss. This curve is the trainer's own masked loss, not <code>pythia eval</code>.</p>
  {curve}
  <h2>Two ways to read the same adapter</h2>
  <table>
    <thead><tr><th></th><th>Completion loss</th><th>pythia eval loss</th><th>pythia eval perplexity</th></tr></thead>
    <tbody>
      <tr><td>Base</td><td>{fmt_loss(result['base']['completion_loss']['loss'])}</td><td>{fmt_loss(result['base']['all_token_eval']['loss'])}</td><td>{result['base']['all_token_eval']['perplexity']:.2f}</td></tr>
      <tr><td>After LoRA</td><td>{fmt_loss(result['trained']['completion_loss']['loss'])}</td><td>{fmt_loss(result['trained']['all_token_eval']['loss'])}</td><td>{result['trained']['all_token_eval']['perplexity']:.2f}</td></tr>
    </tbody>
  </table>
  <p class="note">Completion loss is measured with Pythia on the assistant tokens only. <code>pythia eval</code> reads a text file and scores every token, so the prompt and the wording around the answer stay in the number.</p>
  <h2>Held-out splits</h2>
  <ul>{''.join(split_bits)}</ul>
  <h2>Before and after</h2>
  <table>
    <thead><tr><th>Split</th><th>Request</th><th>Base</th><th>Trained</th><th>Expected</th></tr></thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
</main>
</body>
</html>
"""


def render_index(results: list[dict], out: Path) -> None:
    cards = []
    for result in results:
        pack = result["pack"]
        trained = result["trained"]["test"]
        href = f"{pack['name']}/report.html"
        if "all_fields" in trained:
            score = f"{trained['all_fields']}/{trained['n']} fields"
            detail = f"exact line {trained['exact']}/{trained['n']}"
        else:
            score = f"{trained['exact']}/{trained['n']}"
            detail = "exact match on held-out requests"
        cards.append(
            "<a class='card' href='" + html.escape(href) + "'>"
            f"<span>{html.escape(pack['name'])}</span>"
            f"<b>{html.escape(score)}</b>"
            f"<em>{html.escape(pack['title'])}</em>"
            f"<small>{html.escape(detail)}</small>"
            "</a>"
        )
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Skillcard</title>
<style>
  body {{ margin: 0; font: 16px/1.45 Palatino, "Palatino Linotype", serif; background: #141311; color: #f3efe6; }}
  main {{ max-width: 880px; margin: 0 auto; padding: 42px 22px; }}
  h1 {{ font-size: 40px; margin: 0 0 8px; }}
  p {{ color: #d9d2c5; }}
  .kicker {{ color: #ff4f00; letter-spacing: 0.08em; text-transform: uppercase; font: 12px/1.2 ui-sans-serif, system-ui, sans-serif; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 24px; }}
  a.card {{ display: block; text-decoration: none; color: inherit; background: #1e1c19; border: 1px solid #34302a; border-radius: 14px; padding: 16px; }}
  a.card span {{ color: #b9b3a8; font: 12px ui-sans-serif, system-ui, sans-serif; }}
  a.card b {{ display: block; font: 32px ui-sans-serif, system-ui, sans-serif; margin: 8px 0; }}
  a.card em {{ display: block; font-style: normal; color: #d9d2c5; }}
  a.card small {{ display: block; margin-top: 6px; color: #b9b3a8; font: 12px ui-sans-serif, system-ui, sans-serif; }}
</style>
</head>
<body>
<main>
  <div class="kicker">Skillcard</div>
  <h1>Held-out answers, trained locally</h1>
  <p>Each card is one skill. The model was trained with Pythia on this computer. Held-out requests were never in the training file. Commands are scored by exact match. Notes are scored by exact line and by whether the owner, task, and day are all right.</p>
  <div class="grid">{''.join(cards)}</div>
</main>
</body>
</html>
"""
    out.write_text(page)
