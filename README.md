# Skillcard

Skillcard trains a small skill with [Pythia](https://github.com/PythiaLearning/pythia) and scores only the answers the model was never shown.

Pythia can already fine-tune a model on your machine. What it does not give you is a held-out answer card. `pythia eval` reads a text file and scores every token, including the prompt. A falling training loss can also hide a model that learned the wording of the training rows and still writes the wrong answer. Skillcard keeps a frozen test set, trains with the official `pythia` binary, asks the model to answer, and reports exact match, field accuracy, completion loss, and `pythia eval` side by side.

Two packs ship with the repo:

- `pythia-commands`: turn a short request into one valid `pythia` command.
- `note-actions`: pull the owner, task, and day out of a private note.

Nothing in these packs is a token check. The model, the training, and the scoring all run locally.

## Measured run

These numbers come from one run on 28 December 2026 against the official Pythia 1.3.1 Linux binary. The machine had 4 CPU threads and no GPU. The base model was `HuggingFaceTB/SmolLM2-135M-Instruct`. Each pack used LoRA rank 8, 100 steps, sequence length 128, batch 2, learning rate 3e-4, and seed 1. The test rows were not in the training file.

| Pack | Base | After LoRA | What the score means |
|---|---|---|---|
| `pythia-commands` | 0/14 exact | 10/14 exact | The written command matches the expected line |
| `note-actions` | 0/14 exact, 0/14 fields | 2/14 exact, 14/14 fields | Exact line, and whether owner, task, and day are all right |

Command splits after training: paraphrase 5/6, new file names or step counts 5/8. A sample of 12 training requests was answered exactly, 12/12.

Note splits after training: every split got the three fields right, including names that never appeared in training. The exact line matched on only 2/14 because the model often wrote `due|Monday` or `due =Monday` instead of `due=Monday`.

Loss on the same held-out answers:

| Pack | Completion loss | `pythia eval` loss |
|---|---|---|
| `pythia-commands` | 4.7805 → 0.3633 | 2.9316 → 2.4709 |
| `note-actions` | 1.9484 → 0.0036 | 2.6786 → 2.7418 |

Completion loss counts only the assistant tokens. It is measured with Pythia on the encoded chat. On the note pack, that loss collapsed while `pythia eval` got slightly worse. The trainer's own held-out loss was 4.9682 → 1.1696 for commands and 1.8846 → 0.0012 for notes. Training took 445.5 seconds and 451.7 seconds.

The full cards are in [`results/demo`](results/demo/index.html).

![Skillcard index](docs/skillcard-index.png)

![Command skill card](docs/skillcard-commands.png)

![Note skill card](docs/skillcard-notes.png)

## Run it

Install [Pythia 1.3.1](https://github.com/PythiaLearning/pythia/releases/tag/v1.3.1) and put `pythia` on your `PATH`, or set `PYTHIA_BIN`.

```sh
python3 -m skillcard doctor
python3 -m skillcard demo
```

`demo` downloads SmolLM2-135M-Instruct the first time, trains both packs, and writes `results/demo/index.html`. On the machine above, the two training runs took about 15 minutes, and scoring took several more.

Train one pack:

```sh
python3 -m skillcard run pythia-commands
```

Open the saved card without retraining:

```sh
python3 -m http.server --directory results/demo 8080
```

## How it uses Pythia

Skillcard does not reimplement training or generation.

| Step | Pythia command |
|---|---|
| Fetch the model | `pythia pull` |
| Train the LoRA | `pythia train` on chat JSONL, loss on the assistant turn |
| Answer a held-out request | `pythia generate --chat --temp 0` |
| All-token loss | `pythia eval` |
| Completion loss | `pythia dbg-chat-encode` and `pythia dbg-loss` |

The two debug commands are in the 1.3.1 binary. They are not listed in `pythia help`. Skillcard uses them only to score the assistant tokens of a held-out answer.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

The unit tests check pack loading, the rule that a test request must not appear in training, answer scoring, and report escaping. They do not need a model. The numbers in this README come from the real Pythia run, not from those tests.

## Limitations

- The measured model is SmolLM2-135M-Instruct on CPU. A larger instruct model may follow the answer format more closely.
- Command misses on this run were new words and one generate request: `velvet`, `forest`, `journal.txt`, and `please generate from hello`.
- The note model learned the fields and did not learn the punctuation. Exact match is the strict score; field accuracy is the useful one.
- `pythia eval` is reported because people use it. It is the wrong headline number for a prompt-and-answer skill.
- Completion loss uses Pythia debug commands. A future Pythia release could rename them.
- This repo does not talk to a chain, a wallet, or a payment server.

## Layout

```
packs/                 frozen train and test rows
skillcard/             trainer, scorer, report
results/demo/          the measured cards, adapters, and train logs
docs/                  screenshots of those cards
CONTEST.md             draft Show and tell post, not submitted
```

## License

MIT. See `LICENSE`.
