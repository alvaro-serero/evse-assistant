"""Evaluation maths: correctness, AUROC, threshold choice, cost/accuracy trade-off.

Conventions
-----------
* `wrong[i]` is 1 if the local answer to question i is wrong, else 0.
* A score (EVSE or SE) is good if high scores go with wrong answers.
* AUROC = probability that a random wrong answer gets a higher score than a
  random correct one (ties count 1/2). 0.5 = useless, 1.0 = perfect.
"""

from __future__ import annotations

import random
import re
import string
import unicodedata
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Correctness: does one of the TriviaQA aliases appear in the answer?
# ---------------------------------------------------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation) | {"‘", "’", "´", "`", "“", "”", "–", "—"}


def normalize_answer(text: str) -> str:
    """TriviaQA / SQuAD normalisation: lower case, no accents, punctuation or articles."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")  # strip accents
    text = text.lower()
    text = "".join(" " if ch in _PUNCT else ch for ch in text)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def is_correct(answer: str, aliases: Sequence[str]) -> bool:
    """True if a normalised alias appears in the normalised answer, as whole words."""
    norm_answer = f" {normalize_answer(answer)} "
    for alias in aliases:
        norm_alias = normalize_answer(alias)
        if norm_alias and f" {norm_alias} " in norm_answer:
            return True
    return False


# ---------------------------------------------------------------------------
# AUROC and ROC curve
# ---------------------------------------------------------------------------

def auroc(scores: Sequence[float], wrong: Sequence[int]) -> float:
    """Area under the ROC curve via the Mann-Whitney statistic (handles ties)."""
    scores = np.asarray(scores, dtype=float)
    wrong = np.asarray(wrong, dtype=int)
    pos, neg = scores[wrong == 1], scores[wrong == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def roc_curve(scores: Sequence[float], wrong: Sequence[int]):
    """(false positive rates, true positive rates, thresholds), flagging 'wrong' when score > threshold."""
    scores = np.asarray(scores, dtype=float)
    wrong = np.asarray(wrong, dtype=int)
    thresholds = candidate_thresholds(scores)
    n_pos, n_neg = max(wrong.sum(), 1), max((1 - wrong).sum(), 1)
    tpr = [float(((scores > t) & (wrong == 1)).sum() / n_pos) for t in thresholds]
    fpr = [float(((scores > t) & (wrong == 0)).sum() / n_neg) for t in thresholds]
    return fpr, tpr, list(thresholds)


def candidate_thresholds(scores: Sequence[float]) -> list[float]:
    """Midpoints between consecutive distinct scores, plus one below and one above all."""
    values = np.unique(np.asarray(scores, dtype=float))
    if len(values) == 0:
        return [0.0]
    mids = (values[:-1] + values[1:]) / 2
    return [float(values[0] - 1e-6)] + [float(m) for m in mids] + [float(values[-1] + 1e-6)]


def youden_threshold(scores: Sequence[float], wrong: Sequence[int]) -> tuple[float, float]:
    """Threshold maximising Youden's J = TPR - FPR. Returns (threshold, J).

    J is the vertical distance between the ROC curve and the diagonal: the
    threshold where the score best separates wrong from correct answers.
    Ties are broken towards the higher threshold (fewer API calls).
    """
    fpr, tpr, thresholds = roc_curve(scores, wrong)
    best = max(range(len(thresholds)), key=lambda k: (round(tpr[k] - fpr[k], 12), thresholds[k]))
    return thresholds[best], tpr[best] - fpr[best]


def bootstrap_auroc_ci(scores, wrong, n_boot: int = 2000, seed: int = 0, level: float = 0.95):
    """Percentile bootstrap confidence interval of the AUROC (resampling questions)."""
    rng = random.Random(seed)
    scores, wrong = list(scores), list(wrong)
    n = len(scores)
    values = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        value = auroc([scores[i] for i in idx], [wrong[i] for i in idx])
        if not np.isnan(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Extension: accuracy / cost trade-off of escalation
# ---------------------------------------------------------------------------

def hybrid_outcome(scores, local_correct, api_correct, api_cost, threshold: float) -> dict:
    """What the hybrid system gets on the evaluation set for one threshold."""
    scores = np.asarray(scores, dtype=float)
    local_correct = np.asarray(local_correct, dtype=bool)
    api_correct = np.asarray(api_correct, dtype=bool)
    api_cost = np.asarray(api_cost, dtype=float)
    escalate = scores > threshold
    correct = np.where(escalate, api_correct, local_correct)
    n = len(scores)
    return {
        "threshold": float(threshold),
        "api_calls": int(escalate.sum()),
        "api_call_rate": float(escalate.mean()) if n else 0.0,
        "api_calls_saved": int(n - escalate.sum()),
        "accuracy": float(correct.mean()) if n else 0.0,
        "cost_usd": float(api_cost[escalate].sum()),
        "fixed_by_api": int((escalate & ~local_correct & api_correct).sum()),
        "broken_by_api": int((escalate & local_correct & ~api_correct).sum()),
    }


def tradeoff_curve(scores, local_correct, api_correct, api_cost) -> list[dict]:
    """hybrid_outcome for every useful threshold, from 'escalate all' to 'escalate none'."""
    return [hybrid_outcome(scores, local_correct, api_correct, api_cost, t)
            for t in candidate_thresholds(scores)]


def random_gate_accuracy(local_correct, api_correct, rate: float) -> float:
    """Expected accuracy if a random `rate` fraction of questions were escalated (baseline)."""
    local_acc = float(np.mean(local_correct))
    api_acc = float(np.mean(api_correct))
    return (1 - rate) * local_acc + rate * api_acc


def loo_hybrid_accuracy(scores, local_correct, api_correct) -> float:
    """Leave-one-out estimate of the hybrid accuracy with the Youden threshold.

    For each question, pick the threshold on the 49 others, then apply it to the
    held-out one. This avoids judging the threshold on the questions used to pick it.
    """
    scores = list(scores)
    wrong = [0 if c else 1 for c in local_correct]
    hits = []
    for i in range(len(scores)):
        rest = [j for j in range(len(scores)) if j != i]
        tau, _ = youden_threshold([scores[j] for j in rest], [wrong[j] for j in rest])
        hits.append(api_correct[i] if scores[i] > tau else local_correct[i])
    return float(np.mean(hits)) if hits else float("nan")
