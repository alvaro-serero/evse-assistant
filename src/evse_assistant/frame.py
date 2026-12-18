"""From NLI judgements to a mass function (paper Steps 2, 3 and 4).

Input: the distinct sampled answers and an NLI "entailment matrix"
E[i][j] = NLI(premise=answer_i, hypothesis=answer_j), with the MNLI labels
0 = contradiction, 1 = neutral, 2 = entailment.

Output: an `EvidentialFrame` that says
  * which answers mean the same thing (clusters),
  * which clusters are vaguer versions of others (the "is-a" hierarchy),
  * the frame of discernment Theta and the subset of Theta each cluster covers,
and `assign_masses`, which turns answer probabilities into masses.

Paper running example (Table 1):
    "george vi", "george VI"  -> one cluster (they entail each other)
    "queen elizabeth ii"      -> entails "queen elizabeth", not the reverse,
    "queen elizabeth"         -> so it is the vaguer PARENT of "queen elizabeth ii"
    "edward viii"             -> its own cluster
Frame: theta1 george vi, theta2 queen elizabeth ii,
       theta3 "queen elizabeth, but not queen elizabeth ii" (a filling element),
       theta4 edward viii, theta5 "any other answer" (the unobserved tail).
"queen elizabeth" covers {theta2, theta3}.

The algorithm follows the authors' evsme/evidential_framework_construction.py
(get_semantic_ids_and_hierarchy, eliminate_redundant_relations, build_hierarchy,
build_frame_of_discernement, mass_assignment), split into smaller functions.
scripts/crosscheck_reference.py checks that both give the same EVSE.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import networkx as nx
import numpy as np

log = logging.getLogger(__name__)

ENTAILMENT = 2
UNKNOWN = -1  # relation lost when two clusters that disagree about it are merged
ROOT = "THETA"  # the whole frame: "some answer, we don't know which"
TAIL = "any other answer"


# ---------------------------------------------------------------------------
# Step 2: clusters + "is-a" relations between clusters
# ---------------------------------------------------------------------------

def cluster_answers(entailment: Sequence[Sequence[int]]) -> tuple[list[int], list[tuple[int, int]]]:
    """Group answers that entail each other, and find vaguer / more precise pairs.

    Repeatedly look for a cycle of entailments between current clusters
    (A => B and B => A is the shortest one: same meaning) and merge its first
    edge. The merged cluster keeps a relation with another cluster only if both
    of its parts agreed on it ("prioritising intra-cluster consistency").

    Returns
      cluster_of: cluster id of each answer (ids 0..k-1)
      is_a:       (child, parent) pairs: the child entails the parent, so the
                  parent is vaguer ("queen elizabeth ii" is-a "queen elizabeth").
    """
    rel = np.array(entailment, dtype=int)
    cluster_of = list(range(rel.shape[0]))

    while True:
        n = rel.shape[0]
        edges = [(i, j) for i in range(n) for j in range(n) if i != j and rel[i, j] == ENTAILMENT]
        try:
            cycle = nx.find_cycle(nx.DiGraph(edges), orientation="original")
        except nx.NetworkXNoCycle:
            break
        keep, absorbed = cycle[0][0], cycle[0][1]

        cluster_of = [keep if c == absorbed else c for c in cluster_of]
        for k in range(n):
            if rel[keep, k] != rel[absorbed, k]:
                rel[keep, k] = UNKNOWN
            if rel[k, keep] != rel[k, absorbed]:
                rel[k, keep] = UNKNOWN
        rel = np.delete(np.delete(rel, absorbed, axis=0), absorbed, axis=1)
        cluster_of = [c - 1 if c > absorbed else c for c in cluster_of]

    k = rel.shape[0]
    is_a = [(i, j) for i in range(k) for j in range(k) if i != j and rel[i, j] == ENTAILMENT]
    return cluster_of, is_a


def remove_redundant_edges(edges: Sequence[tuple]) -> list[tuple]:
    """Transitive reduction: drop A->C when A->B->C already says it."""
    graph = nx.DiGraph(list(edges))
    kept = []
    for u, v in list(graph.edges()):
        graph.remove_edge(u, v)
        if not nx.has_path(graph, u, v):
            kept.append((u, v))
        graph.add_edge(u, v)
    return kept


# ---------------------------------------------------------------------------
# Step 3: hierarchy -> frame of discernment
# ---------------------------------------------------------------------------

@dataclass
class EvidentialFrame:
    answers: list[str]                    # distinct answers, in sampling order
    cluster_of: list[int]                 # answer index -> cluster id
    is_a: list[tuple[int, int]]           # (child cluster, parent cluster), reduced
    elements: list[str]                   # readable name of each theta (frame order)
    cluster_sets: list[frozenset]         # cluster id -> subset of Theta
    theta: frozenset = field(default_factory=frozenset)  # the whole frame

    @property
    def n_clusters(self) -> int:
        return len(self.cluster_sets)

    @property
    def frame_size(self) -> int:
        return len(self.elements)

    def cluster_members(self, cluster: int) -> list[str]:
        return [a for a, c in zip(self.answers, self.cluster_of) if c == cluster]

    def cluster_name(self, cluster: int) -> str:
        return " / ".join(self.cluster_members(cluster))


def build_frame(answers: Sequence[str], entailment: Sequence[Sequence[int]]) -> EvidentialFrame:
    """Steps 2 and 3: clusters, hierarchy and the frame of discernment."""
    answers = list(answers)
    if len(answers) != len(entailment):
        raise ValueError("entailment matrix must be len(answers) x len(answers)")
    if not answers:
        raise ValueError("need at least one answer")

    cluster_of, is_a = cluster_answers(entailment)
    clusters = sorted(set(cluster_of))

    def name(node) -> str:
        if node == ROOT:
            return "THETA (any answer)"
        if isinstance(node, str):
            return node
        return " / ".join(a for a, c in zip(answers, cluster_of) if c == node)

    # Clusters that are nobody's child are the most general ones: hang them under THETA.
    has_parent = {child for child, _ in is_a}
    edges: list[tuple] = list(is_a) + [(c, ROOT) for c in clusters if c not in has_parent]
    edges = remove_redundant_edges(edges)

    # "Close the world": a vague cluster with a single more precise child gets an
    # extra child "<vague>, but not <precise>". Without it, "queen elizabeth" and
    # "queen elizabeth ii" would cover exactly the same set.
    for parent in list(dict.fromkeys(p for _, p in edges)):
        if parent == ROOT:
            continue
        children = [c for c, p in edges if p == parent]
        if len(children) == 1:
            edges.append((f"{name(parent)}, but not {name(children[0])}", parent))
    # One more element for every meaning we did not observe at all.
    edges.append((TAIL, ROOT))

    # Leaves of the hierarchy are the elements theta_i of the frame.
    nodes = clusters + [ROOT] + [c for c, _ in edges if isinstance(c, str)]
    parents = {p for _, p in edges}
    leaves = [n for n in nodes if n not in parents]

    children_of: dict = {}
    for child, parent in edges:
        children_of.setdefault(parent, []).append(child)

    covers: dict = {}

    def cover(node) -> frozenset:
        """Subset of Theta covered by a node = union of the leaves below it."""
        if node not in covers:
            if node in children_of:
                covers[node] = frozenset().union(*(cover(c) for c in children_of[node]))
            else:
                covers[node] = frozenset({leaves.index(node)})
        return covers[node]

    return EvidentialFrame(
        answers=answers,
        cluster_of=cluster_of,
        is_a=[(c, p) for c, p in edges if not isinstance(c, str) and p != ROOT],
        elements=[name(e) for e in leaves],
        cluster_sets=[cover(c) for c in clusters],
        theta=cover(ROOT),
    )


# ---------------------------------------------------------------------------
# Step 4: mass assignment
# ---------------------------------------------------------------------------

def cluster_probabilities(frame: EvidentialFrame, answer_probs: Sequence[float]) -> list[float]:
    """p(c|x) = sum of p(s|x) over the distinct answers s in cluster c (equation 2)."""
    probs = [0.0] * frame.n_clusters
    for cluster, p in zip(frame.cluster_of, answer_probs):
        probs[cluster] += p
    return probs


def assign_masses(frame: EvidentialFrame, answer_probs: Sequence[float]) -> dict[frozenset, float]:
    """m(cluster) = p(cluster|x) (eq. 6) and m(THETA) = 1 - observed probability (eq. 7).

    `answer_probs[i]` is p(answers[i] | x): the product of the token
    probabilities of that answer, end-of-sequence token included. Each distinct
    answer is counted once even if it was sampled several times.
    """
    probs = cluster_probabilities(frame, answer_probs)
    total = sum(probs)
    if total > 1.0:
        # Numerical noise can push the sum slightly over 1; the authors renormalise too.
        log.warning("observed probability %.4f > 1, renormalising", total)
        probs = [p / total for p in probs]
        total = 1.0

    masses: dict[frozenset, float] = {}
    for focal, p in zip(frame.cluster_sets, probs):
        masses[focal] = masses.get(focal, 0.0) + p
    if 1.0 - total > 0:
        masses[frame.theta] = masses.get(frame.theta, 0.0) + (1.0 - total)
    return masses
