import json

from evse_assistant.evaluation import analyze, collect
from evse_assistant.fake import FakeAPI, FakeLLM, FakeNLI


class FakeJudge:
    model = "fake-judge"

    def is_correct(self, question, references, candidate):
        return candidate.lower() in [r.lower() for r in references]


def test_collect_and_analyze(tmp_path):
    questions = [
        {"id": "q1", "question": "What is the capital of France?", "answer": "Paris", "aliases": ["Paris"]},
        {"id": "q2", "question": "Who wrote Hamlet?", "answer": "Shakespeare", "aliases": ["William Shakespeare"]},
        {"id": "q3", "question": "Mystery question one?", "answer": "zeta", "aliases": ["zeta"]},
        {"id": "q4", "question": "Mystery question two?", "answer": "eta", "aliases": ["eta"]},
    ]
    records = collect(questions, FakeLLM(), FakeNLI(), tmp_path / "cache", api=FakeAPI("Paris"),
                      judge=FakeJudge())
    assert len(records) == 4 and {"m3", "m5", "m10", "api", "judge_local"} <= set(records[0])
    summary = analyze(records, tmp_path / "out", model_name="fake", api_model="fake")
    assert 0 <= summary["by_m"]["5"]["auroc_evse"] <= 1
    assert "tradeoff" in summary and "judge" in summary
    for f in ["summary.json", "summary.md", "per_question.csv", "roc.png", "tradeoff.png", "m_study.png"]:
        assert (tmp_path / "out" / f).exists(), f
    json.loads((tmp_path / "out" / "summary.json").read_text())
    # second run hits the caches only
    again = collect(questions, FakeLLM(), FakeNLI(), tmp_path / "cache", api=FakeAPI("other"))
    assert again[0]["api"]["text"] == "Paris"
