# nightshift

Better prompts for multi-step agents on local models, with version control for every prompt.

> **Early work.** Everything below runs, but it has only been tested with fake models. There are no results on a real model yet. Trained vectors are planned, not built.

## The idea

Several teams share one local model, so nobody can fine-tune it. Your agent keeps making the same mistakes, and rewording prompts by hand only goes so far. While you are still testing the agent, nightshift will:

1. **pack:** move its prompts out of the code, with no rewrite into a new framework
2. **train:** find the prompt that causes the mistakes and improve only that one, when you ask
3. **version:** keep every version, so you can go back at any time
4. **release:** put the chosen words back into finished code

What you ship does not change by itself, and does not need nightshift.

[PLAN.md](PLAN.md) has the full plan, how it compares with existing tools, and the claims it still has to prove.

## Try it, no GPU needed

```bash
git clone https://github.com/yashwanthchikki/nightshift
cd nightshift
pip install -e .
python -m nightshift.run configs/toy.json
```

This runs the agent on two tiny invented databases, using a fake model made of word matching. It gets 5 of 7 right. Both mistakes come from lookalike tables, such as `orders` and `orders_archive`.

Every decision is saved in `runs/toy-learn/runs.jsonl`: the options, their scores, the prompt and the choice.

You can also fix one decision and let the rest run again, which is what replay will build on:

```python
from nightshift.agent import Agent
from nightshift.agent.model import ToyModel
from nightshift.bench.schema import read_tables
from nightshift.bench.toy import build_toy

agent = Agent(ToyModel(), read_tables(build_toy().databases), max_tables=2)
question = "How many past orders are there in Delhi?"

agent.run(question).sql
# SELECT COUNT(*) FROM orders WHERE city = 'Delhi'            (wrong table)
agent.run(question, force={"table_picker": ["shop.orders_archive"]}).sql
# SELECT COUNT(*) FROM orders_archive WHERE city = 'Delhi'    (right)
```

## Improve your own agent

### 1. Pack

```bash
nightshift pack my_agent --out build --check "python app.py 'a typical question'"
```

This copies the agent to `build/`, moves its prompts into `build/nightshift_cards/` and leaves references behind. Your own code is not changed. It shows you the list first.

`--check` runs your command on both copies and compares every request that reaches the model. If one differs, do not use that build. Without `--upstream`, a stand-in model answers "OK" to everything, so tools are never called. Add `--upstream http://localhost:8000/v1` to use your real model.

**What it finds:** `@tool` docstrings, system messages, and variables or arguments named like a prompt. Add others with `--include NAME`. Text that is put together while the agent runs is left alone and listed. Only Python files are read.

### 2. Train, when you ask for it

Write test questions with known answers in `tests.jsonl`, one on each line. Six is the minimum, and 30 or more is better.

```json
{"question": "How many orders are open in Pune?", "answer": "12"}
```

```bash
nightshift train --tests tests.jsonl --ask "python app.py" --upstream http://localhost:8000/v1
```

It asks your agent every question. For each prompt behind a mistake, your own model writes a few new wordings. Each wording is tried alone, with every other prompt left as it was. The best one is then checked on questions it has not seen. If it does worse there, it is thrown away.

- **Nothing trains by itself.** Starting or restarting the agent never trains and never switches a version. If the power goes during training, nothing has changed.
- **A new version is saved, not used,** until you say so. Add `--use` to switch at once.
- **Your agent's tools really run,** many times. Use test data, and nothing that sends, pays or deletes.
- **An answer is right** if the known answer appears in the reply. For anything else, give your own check with `--judge "python judge.py"`.
- **Your agent** must read its model address from `OPENAI_BASE_URL`, as the OpenAI client and LangChain do.

### 3. Go back and forth

| Command | What it does |
|---|---|
| `nightshift list` | All prompts and the version each one is on |
| `nightshift list NAME` | Every version of one prompt, with scores |
| `nightshift show NAME 6` | The words of version 6 |
| `nightshift diff NAME 3 6` | What changed between two versions |
| `nightshift save NAME new.txt` | Keep your own words as a new version |
| `nightshift use NAME 6` | Switch to version 6 |
| `nightshift rollback NAME` | Back to the version used before. Add a number to choose |
| `nightshift history` | Every change to the whole agent, numbered |
| `nightshift restore 4` | The whole agent, as it was after change 4 |

Version 0 is always your original words. Going back never deletes anything.

The same from Python:

```python
import nightshift

cards = nightshift.load("build")
cards.rollback("system_prompt", 6)
print(cards.words("system_prompt"))
```

All versions are in one folder, `nightshift_versions/`. The agent needs only the `in_use` part. To leave the rest out, put these two lines in `.gitignore`, `.dockerignore` or both:

```
nightshift_versions/*
!nightshift_versions/in_use/
```

Leaving old versions out of git means that they exist only on your computer.

### 4. Release

```bash
nightshift release --out dist
```

This writes finished code with the chosen words where the references were. Use `dist/` for your Docker image, or for tools that you move to an MCP server.

### While you test

To use the packed agent before release, start it through nightshift, which swaps each reference for the version in use:

```bash
cd build
nightshift exec --upstream http://localhost:8000/v1 -- python app.py
```

It logs requests and answers in `nightshift_versions/log/` for 30 days. They hold your users' questions, so they are kept out of git. Change this with `--keep-days`, or use `0` for no logs. Set `NIGHTSHIFT_FROZEN=1` to stop all changes to versions.

## Find the node to blame

```bash
python -m nightshift.replay runs/toy-learn --planted 10
```

For each failed run, this changes one decision at a time and runs the question again. If changing exactly one node fixes it, that node is blamed. If several could fix it, or none can, it says so and blames nobody.

`--planted 10` also breaks nodes on purpose in up to 10 correct runs, to see whether replay can find them. On the toy data it finds all 10. That shows that the code works, not that the idea does: the toy is tiny, and planted mistakes are easier than real ones.

## Use your own model

Any local server with an OpenAI-style address should work, such as vLLM, llama.cpp, Ollama or LM Studio. No GPU or PyTorch is needed on the machine that runs the agent. Edit the address and model name in [configs/toy-server.json](configs/toy-server.json), then:

```bash
python -m nightshift.run configs/toy-server.json
```

Good to know:

- **Thinking models:** turn thinking off, or the short answers get cut off. On vLLM, add `"extra": {"chat_template_kwargs": {"enable_thinking": false}}`.
- **API key:** put it in an environment variable and give that variable's name as `api_key_env`. Never put the key in the config, because the config is saved with each run.
- **Scores:** servers return only the 20 most likely tokens, so unlikely options share one low score. Loading the model with `"kind": "hf"` gives exact scores.
- **Question size:** set `"question_tokens": 256` under `agent` to give every question the same room. Longer ones lose their middle and are marked in the log, or are turned away with `"too_long": "refuse"`. With `"kind": "hf"`, short ones are padded too, so each node's input stays one fixed length (the SQL writer uses a few).

This has been tested against a stand-in server only, not yet against each real one.

## Run it on BIRD

Open [notebooks/kaggle_baseline.ipynb](notebooks/kaggle_baseline.ipynb) on Kaggle with a GPU. It starts with 20 questions and estimates the time for the rest.

Scores from this repo **cannot be compared with the BIRD leaderboard**. The agent has to find the right table among all the databases at once, and the questions are split differently.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Status

- [x] Baseline agent, run log and safe query checker
- [x] Replay that finds the step to blame (toy data only so far)
- [x] The pack command
- [x] Versions, rollback and release
- [x] Training the words of a prompt (fake models only so far)
- [ ] Trained vectors, kept beside the words in each version
- [ ] Results on a real model

## Licence

MIT. See [LICENSE](LICENSE).
