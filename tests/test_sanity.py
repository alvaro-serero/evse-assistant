# tests/test_sanity.py
from evse_assistant.evidence import evse, semantic_entropy

def masses(scale):
    obs = {frozenset({0}): .5*scale, frozenset({1}): .1*scale,
           frozenset({1, 2}): .1*scale, frozenset({3}): .1*scale}
    return {**obs, frozenset(range(5)): 1 - sum(obs.values())}

def test_evse():
    assert round(evse(masses(1.0), 5), 2) == 1.83
    assert round(evse(masses(0.5), 5), 2) == 2.20

def test_se():
    assert round(semantic_entropy([.5, .1, .1, .1]), 2) == 1.55