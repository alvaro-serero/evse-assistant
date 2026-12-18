"""Clients for the distributed setup (bonus): the local LLM and the NLI model run
behind REST servers (see server.py), possibly on other machines.

They expose the same methods as LocalLLM.sample and DebertaNLI.labels, so the
assistant does not know whether its models are local or remote. Set
LLM_SERVER_URL and/or NLI_SERVER_URL in .env to use them.
"""

from __future__ import annotations

from typing import Sequence

from .uncertainty import Sample


class RemoteLLM:
    def __init__(self, url: str, timeout: float = 300.0, client=None):
        import httpx

        self.url = url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)
        info = self.client.get(f"{self.url}/health").json()
        self.model_name = info.get("llm_model", "remote")

    def sample(self, question: str, num_samples: int = 5, max_new_tokens: int = 32,
               seed: int | None = None) -> list[Sample]:
        response = self.client.post(f"{self.url}/sample", json={
            "question": question, "num_samples": num_samples,
            "max_new_tokens": max_new_tokens, "seed": seed})
        response.raise_for_status()
        return [Sample.from_dict(s) for s in response.json()["samples"]]


class RemoteNLI:
    def __init__(self, url: str, timeout: float = 300.0, client=None):
        import httpx

        self.url = url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)

    def labels(self, pairs: Sequence[tuple[str, str]]) -> list[int]:
        response = self.client.post(f"{self.url}/nli", json={"pairs": [list(p) for p in pairs]})
        response.raise_for_status()
        return [int(x) for x in response.json()["labels"]]
