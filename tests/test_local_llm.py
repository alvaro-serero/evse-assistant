"""Checks the hand-written sampling loop on a tiny random model (no download).

The key property: the log-probs recorded while sampling (with the KV cache) are
exactly the log-probs of the same tokens under a plain full forward pass, and
they include the end-of-sequence token.
"""
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from evse_assistant.local_llm import LocalLLM  # noqa: E402


def tiny_llm():
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    specials = ["<pad>", "<eos>", "<user>", "<assistant>", "<unk>"]
    chars = list("abcdefghijklmnopqrstuvwxyz ?.\n")
    vocab = {tok: i for i, tok in enumerate(specials + chars)}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    core.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=core, eos_token="<eos>", pad_token="<pad>",
                                  unk_token="<unk>", additional_special_tokens=["<user>", "<assistant>"])
    tok.chat_template = "{% for m in messages %}<user>{{ m['content'] | lower }}{% endfor %}<assistant>"

    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512,
                         eos_token_id=vocab["<eos>"], pad_token_id=vocab["<pad>"])
    model = Qwen2ForCausalLM(config)
    with torch.no_grad():
        model.lm_head.weight.mul_(0.05)  # near-uniform next-token distribution: EOS comes quickly
    model.generation_config.eos_token_id = vocab["<eos>"]
    return LocalLLM.from_components(model, tok, device="cpu", model_name="tiny")


def test_sampling_logprobs_match_full_forward():
    llm = tiny_llm()
    samples = llm.sample("what is it?", num_samples=6, max_new_tokens=80, seed=1)
    assert len(samples) == 6
    assert any(not s.truncated for s in samples)
    for s in samples:
        assert len(s.token_logprobs) == len(s.token_ids) >= 1
        expected = llm.sequence_logprob("what is it?", s.token_ids)
        assert s.token_logprobs == pytest.approx(expected, abs=1e-4)
        if not s.truncated:
            assert s.token_ids[-1] in llm.eos_ids           # EOS log-prob is included
        assert 0 < s.prob <= 1 and math.isfinite(s.logprob)


def test_seed_is_reproducible_and_greedy_is_single():
    llm = tiny_llm()
    a = llm.sample("q?", num_samples=4, max_new_tokens=20, seed=7)
    b = llm.sample("q?", num_samples=4, max_new_tokens=20, seed=7)
    assert [s.token_ids for s in a] == [s.token_ids for s in b]
    assert len(llm.sample("q?", greedy=True, max_new_tokens=20)) == 1
