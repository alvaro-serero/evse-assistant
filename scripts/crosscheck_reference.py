"""Check our Steps 2-5 against the authors' original implementation.

    git clone https://github.com/lucieK-J/EvidentialSemanticEntropy /tmp/EvSemE
    uv run python scripts/crosscheck_reference.py /tmp/EvSemE

Draws random NLI matrices and answer probabilities, runs both implementations
and compares the EVSE values. Only the authors' pure-Python `evsme` functions
are imported (their torch-based import is stubbed: it is only used by an ablation).
"""
import math
import random
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evse_assistant.evidence import evse  # noqa: E402
from evse_assistant.frame import assign_masses, build_frame  # noqa: E402


def load_reference(repo: str):
    sys.path.insert(0, repo)
    for name in ["semantic_uncertainty", "semantic_uncertainty.uncertainty",
                 "semantic_uncertainty.uncertainty.uncertainty_measures"]:
        sys.modules.setdefault(name, types.ModuleType(name))
    stub = types.ModuleType("semantic_uncertainty.uncertainty.uncertainty_measures.semantic_entropy")
    stub.get_semantic_ids = None
    sys.modules[stub.__name__] = stub
    from evsme import evidential_framework_construction as efc
    from evsme.evidential_entropies import jousselme_entropy
    return efc, jousselme_entropy


def reference_evse(efc, jousselme, answers, matrix, probs):
    hierarchy = efc.build_hierarchy(matrix, answers)
    discernment = efc.build_frame_of_discernement(hierarchy)
    mass = efc.mass_assignment([[math.log(p)] for p in probs], answers, hierarchy, discernment)
    return jousselme(F=mass["F"], M=mass["M"], frame_size=discernment["Omega_size"])


def main(repo: str, trials: int = 2000) -> None:
    efc, jousselme = load_reference(repo)
    rng = random.Random(0)
    worst = 0.0
    for _ in range(trials):
        n = rng.randint(1, 6)
        answers = [f"a{i}" for i in range(n)]
        matrix = [[2 if i == j else rng.choice([0, 1, 2, 2]) for j in range(n)] for i in range(n)]
        raw = [rng.random() for _ in range(n)]
        observed = rng.uniform(0.05, 0.99)
        probs = [r / sum(raw) * observed for r in raw]
        frame = build_frame(answers, matrix)
        ours = evse(assign_masses(frame, probs), frame.frame_size)
        theirs = reference_evse(efc, jousselme, answers, matrix, probs)
        worst = max(worst, abs(ours - theirs))
    print(f"{trials} random cases, max |EVSE ours - EVSE authors| = {worst:.2e} bits")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/EvSemE")
