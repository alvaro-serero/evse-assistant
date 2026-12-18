"""The hybrid assistant: small local model first, Claude only when needed.

    question
       |
       v
    local LLM: sample M=5 answers + token log-probs          (Step 1)
       |
       v
    NLI clustering -> frame -> masses -> EVSE and SE          (Steps 2-5)
       |
       +-- EVSE <= threshold --> return the local answer       (cheap, fast)
       |
       +-- EVSE >  threshold --> ask Claude, return its answer (escalation)

The gate can also use SE instead of EVSE (GATE_SCORE=se), which is how the
evaluation compares the two scores on equal terms.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .api_llm import ApiAnswer
from .config import Settings
from .uncertainty import UncertaintyResult, score_samples


@dataclass
class AssistantResponse:
    question: str
    local: UncertaintyResult
    threshold: float
    gate_score: str
    escalated: bool
    final_answer: str
    answered_by: str                    # "local" or "api"
    api: ApiAnswer | None = None
    api_error: str | None = None
    timings: dict = field(default_factory=dict)  # seconds per stage

    @property
    def score(self) -> float:
        return self.local.score(self.gate_score)

    @property
    def cost_usd(self) -> float:
        return self.api.cost_usd if self.api else 0.0

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "final_answer": self.final_answer,
            "answered_by": self.answered_by,
            "escalated": self.escalated,
            "threshold": self.threshold,
            "gate_score": self.gate_score,
            "local": self.local.to_dict(),
            "api": self.api.to_dict() if self.api else None,
            "api_error": self.api_error,
            "timings": self.timings,
        }


class HybridAssistant:
    def __init__(self, llm, nli, api=None, threshold: float = 1.0, num_samples: int = 5,
                 max_new_tokens: int = 32, gate_score: str = "evse"):
        self.llm = llm
        self.nli = nli
        self.api = api
        self.threshold = threshold
        self.num_samples = num_samples
        self.max_new_tokens = max_new_tokens
        self.gate_score = gate_score

    def assess(self, question: str, num_samples: int | None = None, seed: int | None = None):
        """Steps 1-5 only: sample, cluster and score. Returns (result, timings)."""
        m = num_samples or self.num_samples
        t0 = time.perf_counter()
        samples = self.llm.sample(question, num_samples=m, max_new_tokens=self.max_new_tokens, seed=seed)
        t1 = time.perf_counter()
        result = score_samples(question, samples, self.nli)
        t2 = time.perf_counter()
        return result, {"sampling_s": t1 - t0, "nli_scoring_s": t2 - t1}

    def decide(self, result: UncertaintyResult, threshold: float | None = None,
               gate_score: str | None = None) -> bool:
        """True if the question must be escalated to the API model."""
        tau = self.threshold if threshold is None else threshold
        return result.score(gate_score or self.gate_score) > tau

    def ask(self, question: str, threshold: float | None = None, num_samples: int | None = None,
            gate_score: str | None = None, allow_api: bool = True, seed: int | None = None) -> AssistantResponse:
        question = question.strip()
        if not question:
            raise ValueError("empty question")
        tau = self.threshold if threshold is None else threshold
        gate = gate_score or self.gate_score
        start = time.perf_counter()
        result, timings = self.assess(question, num_samples=num_samples, seed=seed)
        escalate = self.decide(result, tau, gate)

        response = AssistantResponse(
            question=question, local=result, threshold=tau, gate_score=gate,
            escalated=escalate, final_answer=result.best_answer, answered_by="local",
            timings=timings,
        )
        if escalate and allow_api and self.api is not None:
            t = time.perf_counter()
            try:
                response.api = self.api.answer(question)
                if response.api.text:
                    response.final_answer = response.api.text
                    response.answered_by = "api"
                else:
                    response.api_error = f"empty API answer (stop reason: {response.api.stop_reason})"
            except Exception as exc:  # network down, bad key...: fall back to the local answer
                response.api_error = f"{type(exc).__name__}: {exc}"
            response.timings["api_s"] = time.perf_counter() - t
        elif escalate:
            response.api_error = "escalation needed but no API model is configured"
        response.timings["total_s"] = time.perf_counter() - start
        return response


def build_assistant(settings: Settings | None = None, with_api: bool = True) -> HybridAssistant:
    """Create the real assistant from settings (local models, or REST servers if configured)."""
    settings = settings or Settings.from_env()
    if settings.llm_server_url:
        from .remote import RemoteLLM

        llm = RemoteLLM(settings.llm_server_url)
    else:
        from .local_llm import LocalLLM

        llm = LocalLLM(settings.local_model, device=settings.local_device, dtype=settings.local_dtype)
    if settings.nli_server_url:
        from .remote import RemoteNLI

        nli = RemoteNLI(settings.nli_server_url)
    else:
        from .nli import DebertaNLI

        nli = DebertaNLI(settings.nli_model, device=settings.local_device)
    api = None
    if with_api:
        from .api_llm import ClaudeLLM

        api = ClaudeLLM(settings.api_model, effort=settings.api_effort)
    return HybridAssistant(llm, nli, api, threshold=settings.threshold, num_samples=settings.num_samples,
                           max_new_tokens=settings.max_new_tokens, gate_score=settings.gate_score)
