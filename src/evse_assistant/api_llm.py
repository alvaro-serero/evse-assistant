"""The high-level LLM behind the API: Claude, used for escalation and as a judge.

* `ClaudeLLM.answer` is called only when the local model is uncertain.
  Default model: Claude Opus 5.5 (`claude-opus-5-5`) at effort "low": trivia
  questions need knowledge, not long reasoning, and low effort keeps latency
  and cost down.
* `ClaudeJudge.is_correct` is the "API LLM as a judge" extension: Claude Haiku
  5.5 decides whether an answer matches the reference answers, which catches
  correct answers that string matching misses ("JFK" vs "John F. Kennedy").

The key is read by the SDK from ANTHROPIC_API_KEY (set it in the git-ignored
.env file) or from an `ant auth login` profile. It never appears in the code.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from .config import api_cost
from .local_llm import build_user_message

ANSWER_SYSTEM = ("You answer trivia questions. Reply with the answer only: a few words, "
                 "no explanation, no full sentence.")

JUDGE_SYSTEM = ("You grade answers to trivia questions. Given the question, the list of accepted "
                "reference answers and a candidate answer, decide whether the candidate gives the "
                "same answer as one of the references (ignore case, spelling variants, extra words "
                "and missing titles). Reply with exactly one word: CORRECT or INCORRECT.")

# Server-side fallback: if the model declines a request, the API retries it on a
# suitable fallback model inside the same call (beta, opt-in).
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class ApiAnswer:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    stop_reason: str = "end_turn"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ApiAnswer":
        return cls(**d)


def _text_of(response) -> str:
    return "".join(block.text for block in response.content if block.type == "text").strip()


class ClaudeLLM:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", max_tokens: int = 4000,
                 client=None):
        import anthropic

        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = client or anthropic.Anthropic()

    def answer(self, question: str) -> ApiAnswer:
        start = time.perf_counter()
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=ANSWER_SYSTEM,
            output_config={"effort": self.effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
            messages=[{"role": "user", "content": build_user_message(question)}],
        )
        latency = time.perf_counter() - start
        text = _text_of(response) if response.stop_reason != "refusal" else ""
        usage = response.usage
        return ApiAnswer(
            text=text,
            model=response.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=api_cost(self.model, usage.input_tokens, usage.output_tokens),
            latency_s=latency,
            stop_reason=str(response.stop_reason),
        )


class ClaudeJudge:
    def __init__(self, model: str = "claude-haiku-5-5", client=None):
        import anthropic

        self.model = model
        self.client = client or anthropic.Anthropic()
        self.total_cost = 0.0

    def is_correct(self, question: str, references: list[str], candidate: str) -> bool:
        if not candidate.strip():
            return False
        refs = "; ".join(references[:15])
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            system=JUDGE_SYSTEM,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content":
                       f"Question: {question}\nReference answers: {refs}\nCandidate answer: {candidate}"}],
        )
        self.total_cost += api_cost(self.model, response.usage.input_tokens, response.usage.output_tokens)
        verdict = _text_of(response).upper()
        return verdict.startswith("CORRECT")
