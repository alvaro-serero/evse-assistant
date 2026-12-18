"""Lightweight stand-ins for the real models, used by the tests and by the UI's
offline mode (EVSE_FAKE_MODELS=1). They let you exercise the whole pipeline in
seconds without downloading anything. They are NOT used for any result.
"""

from __future__ import annotations

import math
import random
import re

from .api_llm import ApiAnswer
from .uncertainty import Sample

# question keyword -> list of (answer, probability). Probabilities sum to < 1:
# the rest is the unobserved mass.
_CANNED = {
    "france": [("Paris", 0.93), ("paris", 0.04)],
    "coronation": [("george vi", 0.4), ("george VI", 0.1), ("queen elizabeth ii", 0.1),
                   ("queen elizabeth", 0.1), ("edward viii", 0.1)],
    "hamlet": [("William Shakespeare", 0.7), ("Shakespeare", 0.2)],
}


class FakeLLM:
    model_name = "fake-llm"

    def sample(self, question: str, num_samples: int = 5, max_new_tokens: int = 32, seed=None) -> list[Sample]:
        rng = random.Random(seed if seed is not None else question)
        options = next((v for k, v in _CANNED.items() if k in question.lower()), None)
        if options is None:  # unknown question: the fake model guesses wildly
            options = [(f"guess {i}", 0.05 + 0.02 * i) for i in range(6)]
        answers, weights = zip(*options)
        out = []
        for _ in range(num_samples):
            text = rng.choices(answers, weights=weights)[0]
            p = dict(options)[text]
            out.append(Sample(text=text, token_logprobs=[math.log(p)]))
        return out


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class FakeNLI:
    """Entailment if the hypothesis's words are a subset of the premise's words."""
    model_name = "fake-nli"

    def labels(self, pairs):
        return [2 if _words(h) <= _words(p) else 0 for p, h in pairs]


class FakeAPI:
    model = "fake-api"

    def __init__(self, text: str = "George VI", fail: bool = False):
        self.text = text
        self.fail = fail
        self.calls = 0

    def answer(self, question: str) -> ApiAnswer:
        self.calls += 1
        if self.fail:
            raise ConnectionError("API unreachable")
        return ApiAnswer(text=self.text, model=self.model, input_tokens=40, output_tokens=10,
                         cost_usd=0.0004, latency_s=0.01)
