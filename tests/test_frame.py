import pytest

from evse_assistant.frame import assign_masses, build_frame, cluster_answers, remove_redundant_edges
from evse_assistant.evidence import check_mass_function

C, N, E = 0, 1, 2


def test_single_answer():
    frame = build_frame(["paris"], [[E]])
    assert frame.n_clusters == 1 and frame.frame_size == 2   # paris + any other answer
    m = assign_masses(frame, [0.9])
    check_mass_function(m, frame.frame_size)
    assert m[frame.theta] == pytest.approx(0.1)


def test_all_equivalent_merge_into_one_cluster():
    cluster_of, is_a = cluster_answers([[E, E, E], [E, E, E], [E, E, E]])
    assert cluster_of == [0, 0, 0] and is_a == []


def test_chain_of_vagueness():
    # "paris france" => "paris" => "france"? no: build a 3-level chain a => b => c
    answers = ["a b c", "a b", "a"]
    matrix = [[E, E, E], [N, E, E], [N, N, E]]
    frame = build_frame(answers, matrix)
    assert frame.n_clusters == 3
    s0, s1, s2 = frame.cluster_sets
    assert s0 < s1 < s2 < frame.theta
    assert frame.is_a == [(0, 1), (1, 2)]   # a=>c removed by transitive reduction


def test_two_precise_children_need_no_filler():
    answers = ["elizabeth i", "elizabeth ii", "elizabeth"]
    matrix = [[E, C, E], [C, E, E], [N, N, E]]
    frame = build_frame(answers, matrix)
    # elements: elizabeth i, elizabeth ii, any other answer
    assert frame.frame_size == 3
    assert frame.cluster_sets[2] == frame.cluster_sets[0] | frame.cluster_sets[1]


def test_transitive_reduction():
    assert sorted(remove_redundant_edges([(0, 1), (1, 2), (0, 2)])) == [(0, 1), (1, 2)]


def test_masses_renormalised_if_above_one():
    frame = build_frame(["a", "b"], [[E, C], [C, E]])
    m = assign_masses(frame, [0.7, 0.6])
    check_mass_function(m, frame.frame_size)
    assert frame.theta not in m
