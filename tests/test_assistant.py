from evse_assistant.assistant import HybridAssistant
from evse_assistant.fake import FakeAPI, FakeLLM, FakeNLI


def make(threshold, api=None):
    return HybridAssistant(FakeLLM(), FakeNLI(), api or FakeAPI(), threshold=threshold)


def test_confident_question_stays_local():
    api = FakeAPI()
    r = make(1.0, api).ask("What is the capital of France?", seed=0)
    assert r.answered_by == "local" and not r.escalated
    assert r.final_answer.lower() == "paris"
    assert api.calls == 0


def test_uncertain_question_is_escalated():
    api = FakeAPI("Some answer")
    r = make(1.0, api).ask("Who won the 1923 Giro cycling race?", seed=0)
    assert r.escalated and r.answered_by == "api" and r.final_answer == "Some answer"
    assert api.calls == 1 and r.cost_usd > 0


def test_api_failure_falls_back_to_local():
    r = make(0.0, FakeAPI(fail=True)).ask("Who won the 1923 Giro?", seed=0)
    assert r.escalated and r.answered_by == "local" and "ConnectionError" in r.api_error


def test_se_gate_and_no_api():
    r = make(0.0).ask("coronation of whom?", gate_score="se", allow_api=False, seed=1)
    assert r.escalated and r.answered_by == "local"


def test_fake_nli_finds_vagueness():
    r = make(5.0).ask("Crown Imperial coronation march?", num_samples=10, seed=3)
    assert r.local.evse >= 0
