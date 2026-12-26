"""Checks the Hugging Face code with a tiny untrained model. Its answers mean nothing."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from nightshift.agent import Agent
from nightshift.agent.model import HFModel, ModelError
from nightshift.bench.schema import read_tables
from nightshift.bench.toy import build_toy


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    path = tmp_path_factory.mktemp("model")
    vocab = {"<unk>": 0, "<eos>": 1}
    for c in sorted(pre_tokenizers.ByteLevel.alphabet()):
        vocab[c] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>")
    fast.chat_template = "{% for m in messages %}user: {{ m['content'] }}\n{% endfor %}assistant: "
    fast.save_pretrained(path)
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, max_position_embeddings=8192, eos_token_id=1, bos_token_id=1)
    transformers.LlamaForCausalLM(config).save_pretrained(path)
    return str(path)


def test_scores_match_the_full_calculation(folder):
    m = HFModel(folder, dtype="float32", device="cpu")
    labels = m.labels(6)
    got = m.score("pick one", labels)
    ids = m._encode("pick one")
    full = torch.log_softmax(m.model(ids).logits[0, -1], -1)
    want = [full[m.tokenizer.encode(x, add_special_tokens=False)[0]].item() for x in labels]
    assert got.scores == pytest.approx(want, abs=1e-5)
    assert got.prompt_tokens == ids.shape[1]


def test_whole_agent_runs_and_repeats(folder, tmp_path):
    m = HFModel(folder, dtype="float32", device="cpu")
    agent = Agent(m, read_tables(build_toy(str(tmp_path)).databases), max_new_tokens=8)
    a, b = (agent.run("How many orders?", force={"router": "decompose"}) for _ in range(2))
    assert not a.error and [d.output for d in a.decisions] == [d.output for d in b.decisions]


def test_limits(folder):
    m = HFModel(folder, dtype="float32", device="cpu", max_prompt_tokens=10)
    with pytest.raises(ModelError):
        m.score("a much longer prompt than ten tokens", ["A"])
    with pytest.raises(ValueError):
        m.labels(5000)


def test_vectors_in_place_of_text_give_the_same_answer(folder):
    """What vector cards rely on: text turned into vectors beforehand changes nothing."""
    from safetensors import safe_open

    m = HFModel(folder, dtype="float32", device="cpu")
    ids = m._encode("pick a table")
    with safe_open(f"{folder}/model.safetensors", "pt") as f:  # reads one table, not the model
        table = f.get_tensor("model.embed_tokens.weight")
    with torch.inference_mode():
        text = m.model(input_ids=ids).logits
        vectors = m.model(inputs_embeds=table[ids]).logits
    assert torch.equal(text, vectors)


def test_samples(folder):
    m = HFModel(folder, dtype="float32", device="cpu")
    assert m.sample("hello", 6, 3) == m.sample("hello", 6, 3) and len(set(m.sample("hello", 6, 3))) > 1
