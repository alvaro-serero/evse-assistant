import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from evse_assistant.fake import FakeLLM, FakeNLI  # noqa: E402
from evse_assistant.remote import RemoteLLM, RemoteNLI  # noqa: E402
from evse_assistant.server import create_app  # noqa: E402
from evse_assistant.uncertainty import score_samples  # noqa: E402


def test_remote_roundtrip():
    client = TestClient(create_app(FakeLLM(), FakeNLI()))
    llm = RemoteLLM("http://testserver", client=client)
    nli = RemoteNLI("http://testserver", client=client)
    samples = llm.sample("What is the capital of France?", num_samples=5, seed=0)
    assert len(samples) == 5
    local = score_samples("What is the capital of France?", samples, FakeNLI())
    remote = score_samples("What is the capital of France?", samples, nli)
    assert local.evse == pytest.approx(remote.evse)


def test_missing_role_returns_404():
    client = TestClient(create_app(llm=None, nli=FakeNLI()))
    assert client.post("/sample", json={"question": "x"}).status_code == 404
