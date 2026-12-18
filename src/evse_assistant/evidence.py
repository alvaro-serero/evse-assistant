"""Evidence-theory maths behind EVSE (paper Step 5) and Semantic Entropy.

Pure arithmetic: no LLM, no NLI. See docs/01-theory.md for the intuition.

Vocabulary
----------
* Frame of discernment Theta: the elementary meanings theta_1..theta_n an answer
  could have, plus one element for "any other answer". Elements are numbered
  0..n-1 in the code.
* Focal set A: a subset of Theta that carries mass, stored as a ``frozenset`` of
  element numbers. A precise answer is a singleton ({0}); a vague answer is a
  bigger set ({1, 2}); total ignorance is the whole frame.
* Mass function m: ``dict[frozenset, float]`` with values summing to 1.

Formulas (paper equations 3, 4, 8 and 9), all in bits (log base 2):
    entropy(p)  = - sum_i p_i log2 p_i
    BetP(theta) = sum_{A containing theta} m(A) / |A|        (pignistic)
    EVSE        = entropy(BetP)
    SE          = entropy(p(c) / sum_c' p(c'))               (renormalised)

Adapted from the authors' evsme/evidence_theory_utils.py and
evsme/evidential_entropies.py::jousselme_entropy
(github.com/lucieK-J/EvidentialSemanticEntropy), using frozensets instead of
integer bitmasks.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

FocalSet = frozenset
MassFunction = Mapping[frozenset, float]


def entropy(probs: Sequence[float], base: float = 2.0) -> float:
    """Shannon entropy -sum p log p. Zero probabilities contribute nothing (0 log 0 = 0)."""
    return max(0.0, -sum(p * math.log(p, base) for p in probs if p > 0))  # max() avoids printing -0.0


def pignistic(masses: MassFunction, frame_size: int) -> list[float]:
    """Pignistic transform: each set shares its mass equally among its elements."""
    betp = [0.0] * frame_size
    for focal_set, mass in masses.items():
        for element in focal_set:
            betp[element] += mass / len(focal_set)
    return betp


def evse(masses: MassFunction, frame_size: int) -> float:
    """Evidential Semantic Entropy = entropy (bits) of the pignistic probability."""
    return entropy(pignistic(masses, frame_size))


def semantic_entropy(cluster_probs: Sequence[float]) -> float:
    """Semantic Entropy over the observed clusters, after renormalising them to sum to 1.

    The renormalisation is what makes SE blind to unobserved answers: halving
    every p(c) (scenario 2 of the paper) gives exactly the same SE.
    """
    total = sum(cluster_probs)
    if total <= 0:
        raise ValueError("cluster probabilities must have a positive sum")
    return entropy([p / total for p in cluster_probs])


def check_mass_function(masses: MassFunction, frame_size: int, tol: float = 1e-6) -> None:
    """Raise ValueError if `masses` is not a valid mass function on a frame of `frame_size`."""
    total = sum(masses.values())
    if abs(total - 1.0) > tol:
        raise ValueError(f"masses must sum to 1, got {total:.6f}")
    for focal_set, mass in masses.items():
        if mass < -tol:
            raise ValueError(f"negative mass {mass} on {set(focal_set)}")
        if not focal_set:
            raise ValueError("the empty set cannot carry mass")
        if not all(0 <= e < frame_size for e in focal_set):
            raise ValueError(f"focal set {set(focal_set)} has elements outside the frame")
