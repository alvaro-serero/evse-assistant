"""Steps 1-5 glued together: sampled answers + NLI -> EVSE and SE.

`score_samples` is the single entry point used by the assistant, the UI and the
evaluation. It is model-agnostic: anything with a `labels(pairs)` method works
as the NLI judge (DeBERTa locally, a REST client, or a fake in the tests).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Protocol, Sequence

from .evidence import evse, pignistic, semantic_entropy
from .frame import EvidentialFrame, assign_masses, build_frame, cluster_probabilities


@dataclass
class Sample:
    """One sampled answer from the local LLM (Step 1)."""
    text: str
    token_logprobs: list[float]   # log p of each generated token, EOS included
    truncated: bool = False       # True if max_new_tokens was hit before EOS
    token_ids: list[int] = field(default_factory=list)  # generated ids, EOS included

    @property
    def logprob(self) -> float:
        """log p(s|x) = sum of token log-probs, i.e. log of their product (equation 1)."""
        return float(sum(self.token_logprobs))

    @property
    def prob(self) -> float:
        return math.exp(self.logprob)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Sample":
        return cls(text=d["text"], token_logprobs=list(d["token_logprobs"]),
                   truncated=bool(d.get("truncated", False)), token_ids=list(d.get("token_ids", [])))


class EntailmentModel(Protocol):
    def labels(self, pairs: Sequence[tuple[str, str]]) -> list[int]:
        """For each (premise, hypothesis): 0 contradiction, 1 neutral, 2 entailment."""


@dataclass
class UncertaintyResult:
    question: str
    samples: list[Sample]
    frame: EvidentialFrame
    answer_probs: list[float]          # p(s|x) of each distinct answer
    cluster_probs: list[float]         # p(c|x) of each cluster
    masses: dict = field(repr=False)    # focal set -> mass
    betp: list[float] = field(repr=False)
    evse: float = 0.0                   # bits
    se: float = 0.0                     # bits
    unobserved_mass: float = 0.0        # m(THETA | x)

    @property
    def best_cluster(self) -> int:
        return max(range(self.frame.n_clusters), key=lambda c: self.cluster_probs[c])

    @property
    def best_answer(self) -> str:
        """The local model's answer: most probable answer of the most probable cluster."""
        best = self.best_cluster
        candidates = [(p, a) for a, c, p in zip(self.frame.answers, self.frame.cluster_of, self.answer_probs)
                      if c == best]
        return max(candidates)[1]

    def score(self, name: str) -> float:
        return {"evse": self.evse, "se": self.se}[name]

    def clusters_table(self) -> list[dict]:
        """One row per cluster, for display."""
        rows = []
        for c in range(self.frame.n_clusters):
            rows.append({
                "cluster": c,
                "answers": self.frame.cluster_members(c),
                "probability": self.cluster_probs[c],
                "elements": sorted(self.frame.cluster_sets[c]),
                "vague": len(self.frame.cluster_sets[c]) > 1,
            })
        return rows

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "best_answer": self.best_answer,
            "evse": self.evse,
            "se": self.se,
            "unobserved_mass": self.unobserved_mass,
            "samples": [s.to_dict() for s in self.samples],
            "answers": self.frame.answers,
            "answer_probs": self.answer_probs,
            "cluster_of": self.frame.cluster_of,
            "is_a": self.frame.is_a,
            "elements": self.frame.elements,
            "cluster_probs": self.cluster_probs,
            "betp": self.betp,
            "masses": [{"set": sorted(k), "mass": v} for k, v in self.masses.items()],
        }


def unique_answers(samples: Sequence[Sample]) -> tuple[list[str], list[float]]:
    """Distinct answers (first-occurrence order) and their sequence probabilities.

    A string sampled twice is counted once: p(s|x) is the probability of the
    answer itself, not of the draw (paper Step 1: |S_obs| <= M).
    """
    seen: dict[str, float] = {}
    for s in samples:
        seen.setdefault(s.text, s.prob)
    return list(seen), list(seen.values())


def nli_texts(answers: Sequence[str], question: str | None, condition_on_question: bool = True) -> list[str]:
    """Text given to the NLI model for each answer.

    Like the authors (flag condition_on_question, default True) we prefix the
    question, so DeBERTa compares statements: "Who wrote Hamlet? Shakespeare".
    """
    if condition_on_question and question:
        return [f"{question} {a}" for a in answers]
    return list(answers)


def entailment_matrix(answers: Sequence[str], nli: EntailmentModel, question: str | None = None,
                      condition_on_question: bool = True) -> list[list[int]]:
    """E[i][j] = NLI(answer_i => answer_j); the diagonal is 'entailment'. One batched NLI call."""
    texts = nli_texts(answers, question, condition_on_question)
    n = len(texts)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    labels = nli.labels([(texts[i], texts[j]) for i, j in pairs]) if pairs else []
    matrix = [[2] * n for _ in range(n)]
    for (i, j), label in zip(pairs, labels):
        matrix[i][j] = int(label)
    return matrix


def score_from_matrix(question: str, samples: Sequence[Sample],
                      matrix: Sequence[Sequence[int]]) -> UncertaintyResult:
    """Steps 2-5 given a precomputed entailment matrix over the distinct answers."""
    answers, probs = unique_answers(samples)
    frame = build_frame(answers, matrix)
    masses = assign_masses(frame, probs)
    cprobs = cluster_probabilities(frame, probs)
    return UncertaintyResult(
        question=question,
        samples=list(samples),
        frame=frame,
        answer_probs=probs,
        cluster_probs=cprobs,
        masses=masses,
        betp=pignistic(masses, frame.frame_size),
        evse=evse(masses, frame.frame_size),
        se=semantic_entropy(cprobs),
        unobserved_mass=masses.get(frame.theta, 0.0),
    )


def score_samples(question: str, samples: Sequence[Sample], nli: EntailmentModel,
                  condition_on_question: bool = True) -> UncertaintyResult:
    """Full pipeline for one question: NLI matrix, then Steps 2-5."""
    answers, _ = unique_answers(samples)
    matrix = entailment_matrix(answers, nli, question, condition_on_question)
    return score_from_matrix(question, samples, matrix)
