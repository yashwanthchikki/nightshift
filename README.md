# nightshift

Overnight improvement for offline agents that share a model they cannot change.

> **Early work.** The baseline agent, replay and the pack command exist so far. Nothing learns yet, and nothing has been measured on a real model.

## The idea

Several teams share one local model, so nobody can fine-tune it. Your agent keeps making the same mistakes, and rewording prompts by hand only goes so far. The plan is that each night, nightshift will:

1. take the runs that failed
2. replay them with one decision changed, to find the step that caused the failure
3. train a small add-on for that step only
4. test it, then switch it on or throw it away

You would build your agent as usual, with normal text prompts. Just before you make the Docker image, one command moves the prompts into files called cards and leaves references behind. After that, only the cards change.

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

## Pack a finished agent

Build your agent as usual. When it is ready to ship:

```bash
nightshift pack my_agent --out build --check "python app.py 'a typical question'"
```

This copies the agent to `build/`, moves its prompts into `build/nightshift_cards/` and leaves references behind. Your own code is not changed. It shows you the list first.

`--check` runs your command on both copies and compares every request that reaches the model. If one differs, do not ship that build. Without `--upstream`, a stand-in model answers "OK" to everything, so tools are never called. Add `--upstream http://localhost:8000/v1` to use your real model.

**What it finds:** `@tool` docstrings, system messages, and variables or arguments named like a prompt. Add others with `--include NAME`. Text that is put together while the agent runs is left alone and listed. Only Python files are read.

Then start the agent through nightshift, which swaps each reference for its card:

```bash
cd build
nightshift exec --volume /volume --upstream http://localhost:8000/v1 -- python app.py
```

Your agent must read its model address from `OPENAI_BASE_URL`, as the OpenAI client and LangChain do. In a Dockerfile, use that command as the `CMD` and mount a volume at `/volume`:

```dockerfile
# your usual steps, plus:
RUN pip install git+https://github.com/yashwanthchikki/nightshift
COPY build/ /app
WORKDIR /app
CMD ["nightshift", "exec", "--volume", "/volume", "--upstream", "http://model:8000/v1", "--", "python", "app.py"]
```

- **Logs:** requests and answers are kept on the volume for 30 days. They hold your users' questions. Change this with `--keep-days`, or use `0` for no logs.
- **Cards:** `nightshift cards --volume /volume` lists them. `--use NAME=0` goes back to the original text.
- **Freeze:** set `NIGHTSHIFT_FROZEN=1` to stop all changes to cards.
- **Feedback:** each answer carries an `X-Nightshift-Run` header. Send it back to `/nightshift/feedback` as `{"run_id": "...", "good": false}`.

The LangGraph test agent works from start to finish this way. It has not been tried inside a real container yet.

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
- [x] The pack command, for use before building an image
- [ ] One trained add-on
- [ ] The overnight loop
- [ ] Results

## Licence

MIT. See [LICENSE](LICENSE).
