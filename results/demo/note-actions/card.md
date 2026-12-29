# Pull an action out of a private note

Pack `note-actions` · pythia 1.3.1 · HuggingFaceTB/SmolLM2-135M-Instruct

## Held-out answers

| | Exact match |
|---|---|
| Base model | 0/14 (0.0%) |
| After LoRA | 2/14 (14.3%) |

## Held-out fields

All three fields correct: 14/14 (100.0%).
This counts the owner, task, and day even when the model breaks the punctuation.

## Loss on the held-out answers

Completion loss counts only the assistant tokens. `pythia eval` counts every token in a text file, including the prompt.

| | Completion loss | `pythia eval` loss |
|---|---|---|
| Base model | 1.9484 | 2.6786 |
| After LoRA | 0.0036 | 2.7418 |

Trainer held-out loss: 1.8846 → 0.0012.
Training took 451.7s.

## Splits

- paraphrase: exact 1/3 (33.3%), fields 3/3
- seen-combo: exact 1/3 (33.3%), fields 3/3
- new-combo: exact 0/4 (0.0%), fields 4/4
- new-name: exact 0/4 (0.0%), fields 4/4

## Examples

- `Please ask Ada to send the budget by Monday.`
  - base: `I'm sorry for any confusion but as a chatbot designed to assist users in managing their finances, I don't have the capability or ability to provide detailed information about specific tasks or deadlines like "owner`
  - trained: `owner=Ada | task=send the budget|due|Monday`
  - expected: `owner=Ada | task=send the budget | due=Monday`
- `Could you tell Ben to book the room before Tuesday?`
  - base: `Ben is currently working on a project in his spare time that requires him to travel frequently between cities for meetings or conferences, so he needs a place where he can stay overnight without being too busy with work`
  - trained: `owner=Ben | task=book the room | due=Tuesday`
  - expected: `owner=Ben | task=book the room | due=Tuesday`
- `Cora ought to update the slides by Wednesday.`
  - base: `Cora is a 30-day employee of Hugging Face Inc., responsible for managing the company's social media presence, providing training on digital marketing strategies, and ensuring that all employees are aware`
  - trained: `owner=Cora | task=update the slides|due=-Wednesday`
  - expected: `owner=Cora | task=update the slides | due=Wednesday`
- `Ask Drew to call the shop by Thursday.`
  - base: `"Detective James Smith is a 35-year-old detective specializing in homicide cases."`
  - trained: `owner=Drew | task=call the shop | due=Thursday`
  - expected: `owner=Drew | task=call the shop | due=Thursday`
- `Fay should pack the samples by Friday.`
  - base: `Hi Alex! Hi there! I'm here to help you with your project on sustainable agriculture practices for a school assignment about sustainable farming methods, specifically focusing on crop rotation and soil health in permaculture systems`
  - trained: `owner=Fay | task=pack the samples|due|Friday`
  - expected: `owner=Fay | task=pack the samples | due=Friday`
- `Have Eli draft the agenda on Monday.`
  - base: `Hi Eli! Hi Eli! I'm here to help you plan your trip to Japan for your 10th birthday party, which is coming up in a few days. Here's what I can`
  - trained: `owner=Eli | task=draft the agenda on Monday`
  - expected: `owner=Eli | task=draft the agenda | due=Monday`
- `Ada needs to book the room by Friday.`
  - base: `The owner is: Ada Blackwell`
  - trained: `owner=Ada | task=book the room | due|Friday`
  - expected: `owner=Ada | task=book the room | due=Friday`
- `Tell Ben to draft the agenda before Thursday.`
  - base: `Hi Alex! Hi there! I'm here to help you plan your trip to Paris for your 20th birthday party, which is a great opportunity for you and Ben's friendship.`
  - trained: `owner=Ben | task=draft the agenda | due|Thursday`
  - expected: `owner=Ben | task=draft the agenda | due=Thursday`
