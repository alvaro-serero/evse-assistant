"""Step 1: sample M short answers from a local LLM, with exact token log-probs.

We use Hugging Face transformers and write the sampling loop ourselves (about
30 lines) instead of calling `model.generate`. Two reasons:

1. EVSE needs the TRUE probability p(s|x) of each answer, end-of-sequence (EOS)
   token included:  p(s|x) = p(t1|x) p(t2|x,t1) ... p(EOS|x,t1..tn).
   The EOS probability is the model saying "my answer stops here": without it,
   p("george") would include every continuation such as "george vi".
2. Instruct models ship generation defaults (Qwen2.5: temperature 0.7,
   top_p 0.8, top_k 20, repetition_penalty 1.05) that silently change the
   distribution. Our loop samples from softmax(logits) exactly (temperature 1,
   no top-k / top-p), so the samples and the probabilities come from the same,
   unmodified distribution.

How the loop works: we run the prompt once, then repeatedly
  * turn the last logits into log-probabilities (log_softmax),
  * draw one token per sequence (torch.multinomial),
  * record the log-prob of the drawn token,
  * feed the drawn tokens back, reusing the KV cache so earlier tokens are not
    recomputed,
until every sequence has produced EOS or max_new_tokens is reached. The M
sequences share the same prompt, so they are run as one batch of size M.
"""

from __future__ import annotations

import inspect
import logging
from typing import Sequence

from .uncertainty import Sample

log = logging.getLogger(__name__)

BRIEF_PROMPT = "Answer the following question as briefly as possible."


def build_user_message(question: str) -> str:
    return f"{BRIEF_PROMPT}\nQuestion: {question.strip()}"


def pick_device(preferred: str | None = None) -> str:
    import torch

    if preferred and preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    return "cpu"


def pick_dtype(device: str, preferred: str | None = None):
    import torch

    if preferred and preferred != "auto":
        return getattr(torch, preferred)
    return torch.float16 if device in ("cuda", "mps") else torch.float32


class LocalLLM:
    """A local causal LM that returns M sampled answers with their token log-probs."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-3B-Instruct", device: str | None = None,
                 dtype: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = pick_device(device)
        torch_dtype = pick_dtype(self.device, dtype)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype)
        self._setup(model.to(self.device), tokenizer)
        log.info("loaded %s on %s (%s), %.2fB parameters", model_name, self.device, torch_dtype,
                 self.num_parameters / 1e9)

    @classmethod
    def from_components(cls, model, tokenizer, device: str = "cpu", model_name: str = "custom") -> "LocalLLM":
        """Wrap an already-loaded model (used by the tests with a tiny random model)."""
        self = cls.__new__(cls)
        self.model_name = model_name
        self.device = device
        self._setup(model.to(device), tokenizer)
        return self

    def _setup(self, model, tokenizer) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        eos = set()
        for source in (getattr(model.generation_config, "eos_token_id", None), tokenizer.eos_token_id):
            if isinstance(source, int):
                eos.add(source)
            elif source:
                eos.update(source)
        if not eos:
            raise ValueError("model has no end-of-sequence token")
        self.eos_ids = eos
        # transformers >= 5.2x renamed `past_key_values` to `cache`; support both.
        params = inspect.signature(model.forward).parameters
        self._cache_arg = "cache" if "cache" in params else "past_key_values"

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def build_prompt(self, question: str) -> str:
        messages = [{"role": "user", "content": build_user_message(question)}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def sample(self, question: str, num_samples: int = 5, max_new_tokens: int = 32,
               seed: int | None = None, greedy: bool = False) -> list[Sample]:
        """Draw `num_samples` answers at temperature 1 (or the single greedy answer)."""
        import torch

        prompt = self.build_prompt(question)
        # The chat template already contains the special tokens.
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        m = 1 if greedy else num_samples
        ids = ids.repeat(m, 1).to(self.device)
        generator = torch.Generator().manual_seed(seed) if seed is not None else None

        tokens: list[list[int]] = [[] for _ in range(m)]   # answer tokens (no EOS)
        all_ids: list[list[int]] = [[] for _ in range(m)]  # every generated token, EOS included
        logprobs: list[list[float]] = [[] for _ in range(m)]
        done = [False] * m

        with torch.no_grad():
            out = self.model(input_ids=ids, use_cache=True)
            for _ in range(max_new_tokens):
                # True model distribution over the next token (float32 for precision).
                step_logprobs = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1).cpu()
                if torch.isnan(step_logprobs).any():
                    raise FloatingPointError(
                        "NaN log-probs: try LOCAL_DTYPE=float32 or bfloat16 in .env")
                if greedy:
                    next_tokens = step_logprobs.argmax(dim=-1, keepdim=True)
                else:
                    next_tokens = torch.multinomial(step_logprobs.exp(), 1, generator=generator)
                chosen = step_logprobs.gather(1, next_tokens).squeeze(1).tolist()

                for i in range(m):
                    if done[i]:
                        continue  # this sequence already ended; ignore what it generates
                    token = int(next_tokens[i])
                    logprobs[i].append(chosen[i])  # recorded for EOS too
                    all_ids[i].append(token)
                    if token in self.eos_ids:
                        done[i] = True
                    else:
                        tokens[i].append(token)
                if all(done):
                    break
                kv_cache = out["cache"] if "cache" in out else out["past_key_values"]
                out = self.model(input_ids=next_tokens.to(self.device), use_cache=True,
                                 **{self._cache_arg: kv_cache})

        samples = []
        for i in range(m):
            text = self.tokenizer.decode(tokens[i], skip_special_tokens=True).strip()
            samples.append(Sample(text=text, token_logprobs=logprobs[i], truncated=not done[i],
                                  token_ids=all_ids[i]))
            if not done[i]:
                log.warning("answer truncated at %d tokens: %r", max_new_tokens, text)
        return samples

    def sequence_logprob(self, question: str, answer_token_ids: Sequence[int]) -> list[float]:
        """Teacher-forced log-probs of a given token sequence (used to test `sample`)."""
        import torch

        prompt_ids = self.tokenizer(self.build_prompt(question), return_tensors="pt",
                                    add_special_tokens=False)["input_ids"][0].tolist()
        full = torch.tensor([prompt_ids + list(answer_token_ids)], device=self.device)
        with torch.no_grad():
            logits = self.model(input_ids=full).logits[0].float()
        lp = torch.log_softmax(logits, dim=-1).cpu()
        start = len(prompt_ids)
        return [lp[start - 1 + k, t].item() for k, t in enumerate(answer_token_ids)]
