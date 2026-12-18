"""REST server for the distributed setup (bonus).

Run the local LLM and/or the NLI model as a web service, e.g. on a machine with
a GPU, and point the assistant at it:

    # machine A (LLM + NLI), listening on port 8001
    uv run python -m evse_assistant.server --port 8001
    # machine A could serve only one of them: --role llm  or  --role nli

    # machine B (UI), in .env
    LLM_SERVER_URL=http://machine-a:8001
    NLI_SERVER_URL=http://machine-a:8001

Endpoints: GET /health, POST /sample, POST /nli.
"""

from __future__ import annotations

import argparse
from typing import Optional

from pydantic import BaseModel


class SampleRequest(BaseModel):
    question: str
    num_samples: int = 5
    max_new_tokens: int = 32
    seed: Optional[int] = None


class NLIRequest(BaseModel):
    pairs: list[list[str]]


def create_app(llm=None, nli=None):
    """Build the FastAPI app around already-loaded models (either may be None)."""
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="EVSE model server")

    @app.get("/health")
    def health():
        return {"status": "ok",
                "llm_model": getattr(llm, "model_name", None) if llm else None,
                "nli_model": getattr(nli, "model_name", None) if nli else None}

    @app.post("/sample")
    def sample(req: SampleRequest):
        if llm is None:
            raise HTTPException(404, "this server does not host the LLM")
        samples = llm.sample(req.question, num_samples=req.num_samples,
                             max_new_tokens=req.max_new_tokens, seed=req.seed)
        return {"samples": [s.to_dict() for s in samples]}

    @app.post("/nli")
    def nli_labels(req: NLIRequest):
        if nli is None:
            raise HTTPException(404, "this server does not host the NLI model")
        return {"labels": nli.labels([(p, h) for p, h in req.pairs])}

    return app


def main() -> None:
    import uvicorn

    from .config import Settings
    from .local_llm import LocalLLM
    from .nli import DebertaNLI

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--role", choices=["both", "llm", "nli"], default="both")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    settings = Settings.from_env()
    llm = LocalLLM(settings.local_model, settings.local_device, settings.local_dtype) \
        if args.role in ("both", "llm") else None
    nli = DebertaNLI(settings.nli_model, settings.local_device) if args.role in ("both", "nli") else None
    uvicorn.run(create_app(llm, nli), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
