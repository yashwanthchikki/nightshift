# nightshift: build plan

Overnight improvement for offline agents that share a model they cannot change.

## The problem

- Several teams share one local model. Nobody can fine-tune it without changing it for everyone.
- The agent has a fixed workflow with many similar tables and tools. Hand-written prompts stop being enough, and nobody can guess the right wording.
- When a run fails, it is not clear which step caused it.

## The idea

1. Each fixed node in the workflow gets a small **card**: learned numbers stored beside the frozen model.
2. During the day, the agent logs every decision and whether the run succeeded.
3. At night, failed runs are **replayed** with one decision changed at a time. If changing a decision fixes the run, that node gets the blame.
4. Only the blamed node's card is trained.
5. New cards go live only if they pass a fixed test. Otherwise the old ones stay.

**Scope:** fixed workflows only. Prompts that a model writes on demand stay as plain text.

## How people use it

**Nothing changes while you build.** You write prompts as normal text, with any framework. nightshift comes in once, when the agent is finished and about to go into a Docker image.

| When | What happens |
|---|---|
| **Building** | You work as usual. nightshift is not involved |
| **Packing**, just before the image | One command moves each fixed prompt into a card and leaves a reference in its place |
| **Running** | nightshift sits between the agent and the model, and swaps each reference for its card |
| **At night** | Failed runs are replayed, and only the blamed card is improved, tested and switched on |

### Packing

```bash
nightshift pack my_agent/ --out build/ --check "python ask_one_question.py"
```

Before, in a tool's docstring:

```python
@tool
def find_orders(city: str):
    """Find open orders for a city. Do not use this for past orders, which are in ..."""
```

After, in `build/`:

```python
@tool
def find_orders(city: str):
    """[[nightshift:find_orders:0218c834]]"""
```

- **Your source is never edited.** The packed copy goes in a separate folder.
- **You approve the list.** It shows every prompt and tool description it found. You can drop any.
- **Only fixed text moves.** Prompts put together while the agent runs are left alone and listed.
- **Day one is identical.** Each card starts as your exact words, so the model should receive exactly the same request as before. `--check` proves it: it runs your command on both copies, compares every request, and says which cards were never used.
- **The number in the reference** comes from the original text. If the code and the cards do not belong together, the request is refused.

The reference does two jobs. It marks where the card goes, and it tells nightshift which step is calling. That is why this should not depend on the framework.

### In Docker

The image holds the first version of every card. Improved cards live on a **mounted volume**, so they survive restarts and new containers.

- **Empty volume:** start from the cards in the image.
- **New image with a changed prompt:** each card remembers the text it came from. If that text has changed, the learned version is set aside and the new text is used. An old lesson must not override a new instruction.
- **Several containers at once:** they only read cards. One night job writes them, and a new version is switched on in one step. The logs are not yet safe to share between containers.
- **nightshift is not running:** the agent cannot reach its model, so it stops. **One hole is left:** if the agent has a fixed model address and ignores nightshift, the model gets bare references. `nightshift exec` warns about this when the agent stops, but cannot prevent it.
- **Logs on the volume hold users' questions,** so they need a time limit and the same care as any user data.

### Built to be shipped and left alone

Often the developer hands over an image and never sees it again. Nobody at the other end will write a test set. So **the developer provides everything once, at pack time**, and it goes into the image:

1. **A way to rerun one question**, as a single function. Replay needs it.
2. **Which tools are safe to rerun.** Anything that sends, pays or changes data is never rerun. Its saved result is used instead.
3. **A set of test questions with known answers.** New cards must pass it before going live. It is also the one place where replay can be sure that a fix is right.

After that, the container works alone. It learns at night, rolls back if the score drops and writes a short report. One switch freezes all learning.

### Feedback

Every answer has a **run ID**. The front end gets it with the answer and sends it back with a thumbs up or down. The backend then needs one line: `FeedbackLog(path).add(run_id, good=False)`.

Many apps will never add buttons, so nightshift also notices errors, and people asking nearly the same thing again. A vote always beats a guess. No signal means "unknown", never "good".

**The limit:** these signals say that an answer was probably wrong. They do not say what the right answer was, so replay cannot confirm a fix from them alone. Without known answers, nightshift can only count and report such failures. This is open question 1, and the biggest gap between the benchmark and real use.

## Why nightshift, when other tools exist

**What we do not claim:** none of the parts is new. Replay blame, learning beside a frozen model, and local training with a test and rollback all exist already.

**What we claim:** these parts have not been joined into one small, offline library that closes the loop from failure to tested fix. That is what we found in our search so far; check again before release.

| Existing work | What it does well | What it leaves out for this use |
|---|---|---|
| Causal Agent Replay, agent-bisect, CausalFlow | Find the step that caused a failure by rerunning it | They diagnose or repair a run. We found no sign that they train the step that failed |
| COSAC, C3 | Use what-if credit to train several LLM agents | Research training methods, not an overnight add-on for a deployed workflow |
| KV-Skill | Stores skills beside a frozen model, learned from rewards | No per-step blame. Its authors name credit assignment as a limit on long tasks |
| Sleep-Time Training | Improves an agent between sessions | Changes the model's weights, used 8 H800 GPUs and a cloud model for repairs |
| LiveModels, ORIGAMI Evolve | Train add-ons for a local model from feedback, test them, and roll back | From their public descriptions, they improve one model's answers. We saw no blame across the steps of a workflow |
| PinPatch | Keeps the model frozen, finds the step to blame, keeps an edit only if a rerun confirms it | Edits written procedures. It does not train an add-on for each step |
| FineStep | Step-level credit for text-to-SQL, tested on BIRD | Trains the SQL model itself, so it does not fit a shared model |
| GEPA | Improves text prompts from few runs | Leaves text prompts, which still take up context on every call |

**nightshift = replay blame + train only the blamed step + a test before going live + rollback, all offline.**

### Where we try to win

We will not beat every tool at everything. We aim to be the best choice for one case: **a fixed, multi-step agent on a shared local model that nobody may change.** Three things serve that case:

1. **Blame by trying the real alternatives.** The router and table picker choose from fixed lists, so replay can test the other options directly instead of guessing.
2. **Knowing when not to learn.** If no single change fixes a run, or several do, it is marked "unclear" and is not trained on.
3. **Small, separate fixes.** Each step has its own card, so a bad table-picker update can be undone without losing a good router update.

### The claims we must prove

Each claim needs a number. If a number fails, the claim comes out of the readme.

1. **Better blame gives better learning.** Training only the replay-blamed node beats training every node, on the same GPU budget.
2. **Per-step cards beat one add-on for the whole agent.** Compare with a single LoRA trained on all the feedback, with the same test and rollback. This stands in for LiveModels-style tools.
3. **It beats the easy option.** The cards beat a GEPA-improved text prompt that uses the same local model.
4. **It is safe to leave running.** The gate stops bad updates, including ones we plant on purpose.
5. **It is light.** One night runs on free Kaggle GPUs, with no network calls while it works.
6. **It leaves others alone.** With no card loaded, the shared model's output is identical to before.

If claim 3 fails, say so and keep text prompts as a supported card type. The loop is still useful.

## Version 1

A small text-to-SQL agent with three nodes, plus a planner that runs only when the router asks for it:

| Node | Decision | How it answers |
|---|---|---|
| Router | Simple question, or split it up first | Scores a fixed list |
| Table picker | Which tables to use | Scores a fixed list |
| Planner (sometimes) | The steps | Generates text |
| SQL writer | The query | Generates text |

Scoring a fixed list means the first two nodes cannot invent a table name. It also gives replay a ready-made list of alternatives to try.

## Data

BIRD, SQLite version. All databases are opened read-only.

| Set | Source | Use |
|---|---|---|
| Learning stream | Full dev questions that are not in Mini-Dev | Simulated days of use |
| Gate | A fixed slice held out of the learning stream | Decides whether new cards go live |
| Final test | Mini-Dev, 500 questions, 11 databases | Reported once, at the end |

- **Same databases throughout.** Table knowledge learned on one database will not carry over to another, so the split is by question.
- **Remove overlap** between the sets by question and by gold query before anything else.
- **Pool the tables.** A single BIRD database is much smaller than a 100-table system. The table picker therefore chooses from the tables of all 11 databases together.
- Pooling and the custom split mean scores are **not comparable with the BIRD leaderboard**. The write-up must say so.

## Stages

### 1. Baseline agent
Build the three nodes with plain text prompts, a run logger and an execution checker.

**Done when:** the same seed gives the same score twice, and every decision in a run can be read from its log.

### 2. Replay, with no training
We wrote our own small version instead of using an existing tool. Our router and table picker choose from fixed lists, so replay can try each likely alternative directly.

Two rules came out of the first tests on toy data, where it found none of the planted mistakes:
- **A planted fault must stay broken on every rerun.** Otherwise replay is right to call it unstable.
- **A fix must read the right tables, not only return the right rows.** Wrong queries sometimes give the right number by luck.

Plant a known mistake at one node, then see whether replay finds it. Compare against:
- picking a node at random
- always blaming the most common culprit
- averaging blame over many runs (the original A, B, C idea)

Also run it on natural failures, using the tables in the correct query to check table-picker blame.

**Done when:** replay clearly beats all three. **If it does not, stop and rethink before training anything.**

Watch for:
- failures that need two changes at once
- lucky passes, where a wrong query happens to return the right rows
- the number of reruns each failure costs

### 3. Pack
Build the pack command, the references and the volume, with plain text cards and no training. **Built**, for prompts in Python code. Prompts kept in YAML, JSON or text files are not found yet.

Test it on the SQL agent here and on one agent that was not written for nightshift.

**Done when:** the packed agent sends the model exactly the same requests as the original, and a card changed on the volume is still there after the container is replaced.

### 4. One card
Train a card for the table picker only. Replay gives a wrong choice and a right choice for the same question, so training can simply push the right one above the wrong one.

Compare four ways to store what is learned, using the same data:
- KV-Skill style external memory
- soft prompt
- LoRA
- improved text prompt

**Done when:** at least one card beats the hand-written prompt on the gate set.

### 5. The overnight loop
Join it up: day of questions, replay, train the blamed cards, gate, then go live or roll back. Repeat for several simulated days.

- Keep every card version so a rollback is a file swap.
- Penalise cards for moving too far from their starting point.

**Done when:** the score over simulated days is plotted, including days when the gate rejected the update.

### 6. Final results and release
Run Mini-Dev once, with three seeds. Publish the code, readme and a short post.

## What to report

| Question | Measure |
|---|---|
| Does replay find the right node? | Blame accuracy against the three baselines |
| Does the agent improve? | Correct results per simulated day |
| Is it cheaper to run? | Prompt tokens and seconds per question |
| What does a night cost? | GPU minutes, split into replay and training |
| Which part matters? | Results with replay off, and with the gate off |

The comparison that matters most is **training the blamed node against training every node, on the same GPU budget**.

## Compute

Kaggle: about 30 GPU hours a week, 12 hours per session, two T4s with 16 GB each.

- A 9-hour run uses nearly a third of the week, so plan for **about three long runs a week**, not one a day.
- Save progress after every step so a stopped session can resume.
- Use a model of about 3 to 4 billion parameters. The model name is a setting, not hard-coded.
- Time 20 questions before the first long run. Nobody should guess how long a night takes.

## What makes it a library people would pick

- **One command, at the end.** Nobody has to change how they build. See "How people use it".
- **Works with the model server people already run.** Anything with an OpenAI-style address: vLLM, llama.cpp, Ollama, LM Studio.
- **Works on workflows people already have.** The agent only changes its model address. nightshift sits in between and finds each step by its reference.
- **Runs with no GPU in five minutes.** A toy example on a fake database, so a visitor sees the loop work before installing anything heavy.
- **Shows its reasoning.** Each night writes a one-page report: what failed, which node was blamed, what changed, and whether it went live.

### Fixed input length

Every question should give the model an input of the same size. Two settings control it:

| Setting | What it fixes | Status |
|---|---|---|
| `question_tokens` | Room for the question and its hint together. 256 for BIRD | Built, for the test agent |
| `card_tokens` | Length of a vector card, however long the original prompt was | Comes with vector cards |

- **A node's length** is its own prompt plus the room for a question. It is worked out once, at the start, so a short prompt never takes a long context.
- **Short questions are padded.** The padding is hidden from the model, so the answer does not change.
- **Long questions lose their middle** and the run is marked. Set `too_long` to `refuse` to turn them away instead.
- **The SQL writer** sees different tables each time, so it uses multiples of 512 instead of one length.
- **Hugging Face only.** Other servers arrange their own input. There, only the limit on the question applies, and its size is an estimate.
- **Not yet faster.** Padding alone adds a little work. The gain should come from compiling the model once for each fixed size, which is not built and needs a real GPU to measure.
- **Packed agents** do not have this limit yet.

### What works where

Vector cards cannot work everywhere, because most servers accept only text. So there are two kinds of card, and the same loop runs on both.

| Model setup | Log and replay | Text cards | Vector cards |
|---|---|---|---|
| Hugging Face, in the same process | Yes | Yes | Yes |
| vLLM started with `--enable-prompt-embeds` | Yes | Yes | Yes, but vLLM says to enable it for trusted users only |
| Any other OpenAI-style server | Yes | Yes | No |

- **Training vector cards** always needs a Hugging Face copy of the same model, for the night only.
- **A vector card fits one model only.** Changing the model means training it again. Text cards carry over, but should be tested again.
- **Tool descriptions use text cards.** They are sent as structured data, where vectors do not fit.
- KV-Skill style cards change the model's inner layers, so they need more than an address. Treat them as Hugging Face only.

### The readme, in order

1. One sentence and one chart: score per simulated night, against the alternatives.
2. The five-minute example.
3. The comparison table from this plan.
4. Results, including what did not work.
5. When **not** to use it: prompts that change while running, cloud-only models, or too little feedback.

## Repo layout

```
nightshift/
  agent/      nodes, workflow, run logger
  pack/       move prompts into cards, leave references
  replay/     change one decision, rerun, assign blame
  cards/      storage types, save, load, versions
  train/      card training, gate, rollback
  bench/      BIRD loading, splits, execution checker
configs/      model, data and run settings
notebooks/    one Kaggle notebook that clones the repo and runs a config
tests/        small fake database, runs without a GPU
```

## Rules

- Public data only. No code, schema, prompt or detail from any employer or client system.
- Check the KV-Skill licence before copying any of its code.
- Check the terms for BIRD (CC BY-SA 4.0) and the chosen model before release.

## Open questions

1. **Who says a replay worked outside a benchmark?** BIRD has correct answers. Real use does not. Options: a saved set of questions with known answers, corrected queries from users, or only trusting failures that raise an error.
2. **Where does training run?** It needs the model to run backwards, so it needs either a separate copy of the same model or quiet hours on the shared server.
3. **Which base model?** Pick one whose licence and origin suit the restricted settings this is aimed at.

## Later, as theory only

- **Group cards:** one user gives too little feedback to learn from. Cluster similar users and pool their feedback, with a shared card, then a group card, then a small personal adjustment.
- **Small router:** train a tiny model such as Laya on the same feedback.
- **Smaller cards:** compress them once they work.
- **Readable cards:** turn a card back into text so a person can check what it learned.
