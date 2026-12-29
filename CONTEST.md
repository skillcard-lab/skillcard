# Draft contest submission

This is a draft for Show and tell. It has not been posted.

## Title

Skillcard: train a local skill with Pythia and score the answers it has never seen

## Post

I built Skillcard on the official Pythia 1.3.1 command line. It teaches a small model one skill, then scores only held-out requests.

Pythia already trains and chats on your own machine. The gap I kept hitting is the score. `pythia eval` reads a text file and counts every token, including the prompt. The trainer's held-out loss can fall to almost zero while the model still writes the wrong line. Skillcard keeps the test rows out of the training file, trains with `pythia train`, answers with `pythia generate --chat --temp 0`, and puts four numbers on one card:

- exact match on the held-out answers
- field accuracy, when the skill is a set of fields
- completion loss on the assistant tokens only
- `pythia eval` on the same held-out text, labeled as an all-token score

### What I trained

Both packs use `HuggingFaceTB/SmolLM2-135M-Instruct`.

1. `pythia-commands`. The request is a sentence such as "please train notes.txt for 40 steps". The answer is one command, such as `pythia train HuggingFaceTB/SmolLM2-135M-Instruct notes.txt --steps 40`. The held-out set includes new wording and file names or step counts that were not in training.
2. `note-actions`. The request is a short private note. The answer is `owner=NAME | task=TASK | due=DAY`. The held-out set includes new combinations and two names that never appear in training.

No chain reads, no wallet, no payment server.

### How

```sh
python3 -m skillcard doctor
python3 -m skillcard demo
```

Skillcard calls the Pythia binary. It does not train in another library.

- `pythia pull` fetches the model
- `pythia train` fits a LoRA on chat JSONL
- `pythia generate --chat --temp 0` writes each held-out answer
- `pythia eval` gives the all-token loss
- `pythia dbg-chat-encode` and `pythia dbg-loss` give completion loss on the assistant tokens

The debug commands are in the 1.3.1 binary. They are not printed by `pythia help`.

### Measured result

One run, 28 December 2026, Pythia 1.3.1, 4 CPU threads, no GPU. LoRA rank 8, 100 steps, sequence 128, batch 2, learning rate 3e-4, seed 1.

`pythia-commands`:

- exact match: 0/14 before, 10/14 after
- paraphrase: 5/6
- new file name or step count: 5/8
- sample of training requests: 12/12 exact
- completion loss: 4.7805 → 0.3633
- `pythia eval` loss: 2.9316 → 2.4709
- trainer held-out loss: 4.9682 → 1.1696
- training time: 445.5 seconds

`note-actions`:

- exact match: 0/14 before, 2/14 after
- all three fields correct: 0/14 before, 14/14 after
- new names Gus and Hal: fields 4/4, exact line 0/4
- completion loss: 1.9484 → 0.0036
- `pythia eval` loss: 2.6786 → 2.7418
- trainer held-out loss: 1.8846 → 0.0012
- training time: 451.7 seconds

The note result is the reason the card shows more than one score. Completion loss and the trainer loss both look finished. `pythia eval` moved the wrong way. The model had the owner, the task, and the day on every held-out note, including names it had not seen, and it still missed the exact punctuation on 12 of 14 lines.

Command misses on this run:

- `please generate from hello` → `pythia eval HuggingFaceTB/SmolLM2-135M-Instruct`
- `evaluate journal.txt` → `pythia eval HuggingFaceTB/SmolLM2-135M-Instructfirehose`
- `tokenize velvet` → a broken `--text` value
- `generate from forest` → `pythia transform ...`

### What I would like Pythia to adopt

A held-out answer score next to `pythia eval`, with the loss counted on the completion or the assistant turn. The trainer already uses that mask. The eval command does not.

### Reproduce

The measured cards, adapters, and train logs are in `results/demo/`. `python3 -m unittest discover -s tests -v` checks the scorer and the packs. Those tests do not replace the Pythia run.

### Limits

This is a 135M model on CPU. It is a skill card, not a general assistant. The note parser accepts broken separators when it scores fields; exact match stays strict.
