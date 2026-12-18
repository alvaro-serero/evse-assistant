"""Sanity check required by the brief: the paper's running example.

Kunitomo-Jacquin et al. (EACL 2026), Tables 1 and 2: SE = 1.55 bits in both
scenarios, EVSE = 1.83 (scenario 1) and 2.20 (scenario 2).
"""
import math

import pytest

from evse_assistant.evidence import check_mass_function, evse, pignistic, semantic_entropy
from evse_assistant.frame import assign_masses, build_frame
from evse_assistant.uncertainty import Sample, score_from_matrix


def masses(scale):
    """Caption of Table 2. Elements 0..4 = theta1..theta5; scale 1 = scenario 1, 0.5 = scenario 2."""
    obs = {frozenset({0}): .5 * scale, frozenset({1}): .1 * scale,
           frozenset({1, 2}): .1 * scale, frozenset({3}): .1 * scale}
    return {**obs, frozenset(range(5)): 1 - sum(obs.values())}


def test_evse():
    assert round(evse(masses(1.0), 5), 2) == 1.83
    assert round(evse(masses(0.5), 5), 2) == 2.20


def test_se():
    assert round(semantic_entropy([.5, .1, .1, .1]), 2) == 1.55
    assert round(semantic_entropy([.25, .05, .05, .05]), 2) == 1.55  # blind to the unobserved mass


def test_pignistic_matches_table2():
    check_mass_function(masses(1.0), 5)
    assert pignistic(masses(1.0), 5) == pytest.approx([0.54, 0.19, 0.09, 0.14, 0.04])
    assert pignistic(masses(0.5), 5) == pytest.approx([0.37, 0.195, 0.145, 0.17, 0.12])


# End to end: from the five answers and the NLI judgements of Example 2.
ANSWERS = ["george vi", "george VI", "queen elizabeth ii", "queen elizabeth", "edward viii"]
C, N, E = 0, 1, 2
MATRIX = [  # MATRIX[i][j] = NLI(ANSWERS[i] => ANSWERS[j])
    [E, E, C, C, C],
    [E, E, C, C, C],
    [C, C, E, E, C],   # queen elizabeth ii => queen elizabeth
    [C, C, N, E, C],   # queen elizabeth =/=> queen elizabeth ii
    [C, C, C, C, E],
]
TABLE1 = {1: [0.4, 0.1, 0.1, 0.1, 0.1], 2: [0.2, 0.05, 0.05, 0.05, 0.05]}


def samples(scenario):
    return [Sample(a, [math.log(p)]) for a, p in zip(ANSWERS, TABLE1[scenario])]


def test_frame_matches_paper():
    frame = build_frame(ANSWERS, MATRIX)
    assert frame.cluster_of == [0, 0, 1, 2, 3]
    assert frame.is_a == [(1, 2)]
    assert frame.frame_size == 5
    assert frame.cluster_sets[1] < frame.cluster_sets[2]   # qe ii is strictly inside qe


@pytest.mark.parametrize("scenario, expected", [(1, 1.83), (2, 2.20)])
def test_end_to_end(scenario, expected):
    result = score_from_matrix("q", samples(scenario), MATRIX)
    assert round(result.evse, 2) == expected
    assert round(result.se, 2) == 1.55
    assert result.unobserved_mass == pytest.approx(0.2 if scenario == 1 else 0.6)
    assert result.best_answer == "george vi"


def test_duplicates_counted_once():
    s = samples(1) + [Sample("george vi", [math.log(0.4)])]
    assert round(score_from_matrix("q", s, MATRIX).evse, 2) == 1.83


def test_no_unobserved_mass_no_relation_gives_se():
    frame = build_frame(["a", "b"], [[E, C], [C, E]])
    m = assign_masses(frame, [0.75, 0.25])
    assert frame.theta not in m
    assert evse(m, frame.frame_size) == pytest.approx(semantic_entropy([0.75, 0.25]))
