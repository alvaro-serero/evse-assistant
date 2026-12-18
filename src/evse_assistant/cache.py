"""A tiny JSON cache on disk.

The brief recommends caching the sampled answers and probabilities, so scores
can be recomputed without re-running the model. We cache three things, each in
its own file under cache/:
  samples.json  question -> the sampled answers with their token log-probs
  nli.json      (premise, hypothesis) -> NLI label
  api.json      question -> Claude's answer, tokens and cost (so the evaluation
                never pays twice for the same call)
The files are plain JSON, so they can be inspected by hand.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def make_key(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class JsonCache:
    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.data: dict[str, Any] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any, save: bool = True) -> None:
        self.data[key] = value
        if save:
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)  # atomic: a crash never leaves a half-written cache


class CachedNLI:
    """Wraps any NLI model so its labels are remembered on disk."""

    def __init__(self, nli, cache: JsonCache):
        self.nli = nli
        self.cache = cache

    def labels(self, pairs):
        keys = [make_key(p, h) for p, h in pairs]
        missing = [(pair, k) for pair, k in zip(pairs, keys) if k not in self.cache]
        if missing:
            new_labels = self.nli.labels([pair for pair, _ in missing])
            for (_, k), label in zip(missing, new_labels):
                self.cache.set(k, int(label), save=False)
            self.cache.save()
        return [int(self.cache.get(k)) for k in keys]
