"""NLI judge for Step 2: does answer A entail answer B?

microsoft/deberta-large-mnli (435M parameters) reads a (premise, hypothesis)
pair and predicts contradiction / neutral / entailment. With the question
prefixed to both answers:
    premise    "Who succeeded Edward VIII? queen elizabeth ii"
    hypothesis "Who succeeded Edward VIII? queen elizabeth"
gives entailment (the precise answer implies the vague one), while the reverse
pair gives neutral. That asymmetry is what lets EVSE detect vague answers.

All ordered pairs of one question are scored in a single batch, and results are
memoised, because the same pairs come back when the UI re-runs a question.
"""

from __future__ import annotations

from typing import Sequence

from .local_llm import pick_device

# microsoft/deberta-large-mnli only ships a pre-2019 pickle checkpoint, which
# torch >= 2.6 refuses to load safely. We convert it once to safetensors, from
# an exact commit of Microsoft's official repo whose file hash we check first.
_LEGACY_CHECKPOINTS = {
    "microsoft/deberta-large-mnli": (
        "7296194b9009373def4f7c5dad292651e4b5cf4e",
        "3abd875c9e6dd137a689a1fa1a433f0c2d6bc7462afc42a0095878f88f23be87",
    ),
}


def resolve_model_path(model_name: str) -> str:
    """Return a local safetensors copy for models that only ship a legacy checkpoint."""
    if model_name not in _LEGACY_CHECKPOINTS:
        return model_name
    import hashlib
    from pathlib import Path

    from .config import CACHE_DIR

    revision, sha256 = _LEGACY_CHECKPOINTS[model_name]
    local = Path(CACHE_DIR) / "models" / model_name.replace("/", "__")
    if (local / "model.safetensors").exists():
        return str(local)

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    path = hf_hub_download(model_name, "pytorch_model.bin", revision=revision)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"checksum mismatch for {model_name} checkpoint")
    state_dict = torch.load(path, map_location="cpu", weights_only=False)  # verified official file
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    model = AutoModelForSequenceClassification.from_config(config)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if [k for k in missing if "position_ids" not in k]:
        raise RuntimeError(f"{model_name}: weights missing from checkpoint: {missing[:5]}")
    local.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(local, safe_serialization=True)
    AutoTokenizer.from_pretrained(model_name, revision=revision).save_pretrained(local)
    return str(local)

CONTRADICTION, NEUTRAL, ENTAILMENT = 0, 1, 2
_LABELS = {"contradiction": CONTRADICTION, "neutral": NEUTRAL, "entailment": ENTAILMENT}


class DebertaNLI:
    def __init__(self, model_name: str = "microsoft/deberta-large-mnli", device: str | None = None,
                 batch_size: int = 32):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = pick_device(device)
        self.batch_size = batch_size
        path = resolve_model_path(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        # Map the model's own label order onto our 0/1/2 convention, by label name.
        self.to_ours = {int(i): _LABELS[name.lower()] for i, name in self.model.config.id2label.items()}
        self.cache: dict[tuple[str, str], int] = {}

    def labels(self, pairs: Sequence[tuple[str, str]]) -> list[int]:
        import torch

        todo = list(dict.fromkeys(p for p in pairs if p not in self.cache))
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            inputs = self.tokenizer([p for p, _ in batch], [h for _, h in batch], return_tensors="pt",
                                    padding=True, truncation=True, max_length=256).to(self.device)
            with torch.no_grad():
                predicted = self.model(**inputs).logits.argmax(dim=-1).tolist()
            for pair, label in zip(batch, predicted):
                self.cache[pair] = self.to_ours[label]
        return [self.cache[p] for p in pairs]

    def label(self, premise: str, hypothesis: str) -> int:
        return self.labels([(premise, hypothesis)])[0]
