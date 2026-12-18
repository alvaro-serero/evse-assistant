# Design and how it maps to the paper

This document explains how the code is organised, which paper step each part
implements, and why each design choice was made. It is written to be defended
orally.

## Architecture

```
                 ┌──────────────────────────── local machine (MacBook, Apple GPU "mps") ───────────────────────────┐
question ──────► │ local_llm.py      Qwen2.5-3B-Instruct: M=5 samples, token log-probs incl. EOS      (Step 1)      │
                 │ nli.py            DeBERTa-large-MNLI: entailment between every ordered pair         (Step 2)      │
                 │ frame.py          clusters, is-a hierarchy, frame of discernment, masses            (Steps 2-4)   │
                 │ evidence.py       pignistic probability, EVSE, SE                                   (Step 5)      │
                 │ assistant.py      EVSE <= threshold ? local answer : escalate                                     │
                 └───────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                                 │ only if EVSE > threshold
                                                                 ▼
                                                api_llm.py   Claude Opus 5.5 (Anthropic API)
```

Supporting modules: `uncertainty.py` (glue for Steps 1-5), `cache.py` (JSON
caches), `metrics.py` (AUROC, threshold, trade-off), `evaluation.py`
(TriviaQA run), `viz.py` (charts), `server.py` / `remote.py` (distributed
mode), `cli.py` (command line), `fake.py` (offline stand-ins for tests),
`app.py` (Streamlit UI).

## Paper step by step

| Paper | Code | What happens |
| --- | --- | --- |
| Eq. 1, Step 1 | `LocalLLM.sample` | p(s\|x) = product of token probabilities, EOS token included, sampled at temperature 1 |
| Step 2 | `frame.cluster_answers` | merge cycles of entailment (A⇒B⇒A = same meaning); leftover one-way entailments are is-a relations |
| Step 3 | `frame.build_frame` | hierarchy → frame Θ; filling element for a vague cluster with one child; one tail element for unseen meanings |
| Eq. 6-7, Step 4 | `frame.assign_masses` | m(cluster) = Σ p(s\|x); m(Θ) = 1 − Σ over observed answers |
| Eq. 9 | `evidence.pignistic` | BetP(θ) = Σ over A∋θ of m(A)/\|A\| |
| Eq. 8, Step 5 | `evidence.evse` | EVSE = entropy of BetP, in bits |
| Eq. 4 | `evidence.semantic_entropy` | SE = entropy of the observed clusters renormalised to sum to 1 |

Steps 2-5 are a rewrite of the authors' `evsme` code (which the brief allows
us to adapt). `scripts/crosscheck_reference.py` runs both on 2,000 random NLI
matrices: the EVSE values agree to within 1e-15 bits.

## Design decisions

**Local model: Qwen/Qwen2.5-3B-Instruct (3.09B parameters, float16 on the
Apple GPU).** It is in the 1B-8B range, ungated on Hugging Face (no licence
request, unlike Llama), strong on factual QA for its size, and fits easily in
18 GB of unified memory next to DeBERTa (about 6 GB + 1.6 GB). A 7B model in
float16 (15 GB) would not leave room for the NLI model and the UI.

**Hugging Face transformers rather than Ollama.** The brief requires access to
token log-probabilities. EVSE also needs the log-probability of the
end-of-sequence token, which Ollama does not reliably expose. transformers
gives us the full next-token distribution at every step.

**Our own sampling loop instead of `model.generate`.** Qwen2.5 ships default
generation settings (temperature 0.7, top-p 0.8, top-k 20, repetition penalty
1.05). `generate` starts from these model defaults, so forgetting to override
any one of them silently changes the distribution we sample from, and p(s\|x)
would no longer match how the answers were drawn. Our 30-line loop samples exactly
from softmax(logits) at temperature 1 and records the log-probability of every
drawn token, EOS included. `tests/test_local_llm.py` checks on a tiny random
model that these log-probs equal a full teacher-forced forward pass.

**Why the EOS probability matters.** Without EOS, p("george") is the
probability that the answer *starts with* "george", which includes "george vi".
With EOS, each answer is a complete, distinct event, so probabilities of
different answers can be added and 1 − Σ p is the probability of everything
else (the paper's m(Θ)).

**Distinct answers counted once.** If "Paris" is sampled three times, its
probability enters the masses once. p(s\|x) is the probability of the string,
not of a draw; counting duplicates would double-count and can push the total
above 1. This matches the paper (|S_obs| ≤ M) and the authors' code.

**NLI: microsoft/deberta-large-mnli, answers prefixed with the question.**
This is the model suggested by the brief and used by the authors. Prefixing
the question (the authors' default `condition_on_question=True`) makes DeBERTa
compare statements ("Who wrote Carmen? Bizet") rather than bare names. All
ordered pairs of one question are scored in one batch and cached.
The model only ships an old pickle checkpoint, which recent PyTorch refuses
to load safely. `nli.resolve_model_path` converts it once to safetensors in
`cache/models/`, from a fixed commit of Microsoft's repository whose SHA-256
is checked first; after that only the safe copy is loaded.

**Strict two-way entailment for "same meaning".** Two answers are merged only
if each entails the other. One-way entailment is not ignored: it becomes an
is-a relation, which is how EVSE represents vague answers.

**SE computed on the same clusters and probabilities as EVSE.** We use the
paper's equation 4 with raw (not length-normalised) sequence probabilities.
The only differences between the two scores are then exactly the two ideas of
the paper: the unobserved mass and the vague answers. That makes the AUROC
comparison fair.

**Bits.** All entropies use log base 2, because the brief's reference values
(1.83, 2.20, 1.55) are in bits. The base only rescales scores, so it changes
neither the AUROC nor the decisions (the threshold rescales with it).

**The local answer.** The answer returned by the local model is the most
probable answer of the most probable cluster. It comes from the same samples
as the uncertainty, so no extra generation is needed.

**Escalation model: Claude Opus 5.5 (`claude-opus-5-5`) at effort "low".**
Trivia needs knowledge, not long reasoning; low effort keeps the latency and
cost per call small. Server-side refusal fallback is enabled
(`fallbacks="default"`), so a declined request is retried on a suitable model
inside the same call. If the API fails (network, key), the assistant falls
back to the local answer and says so in the UI.

**Threshold: Youden's J on the ROC of EVSE.** See `03-evaluation.md`.

**Caching.** Samples, NLI labels, Claude answers and judge verdicts are
cached as JSON in `cache/`. Re-running the evaluation or changing the
analysis costs no model time and no API money, as the brief recommends.

**Security.** The API key is read from `ANTHROPIC_API_KEY` in `.env`, which is
git-ignored. No key appears in the code or in the repository.

## Bonus features

* Uncertainty gauge with green / orange / red zones around the threshold.
* Cluster and mass visualisation: the frame of discernment as a graph (vague
  clusters in orange, filling and tail elements dashed), the masses with m(Θ)
  highlighted, and BetP split into "from observed clusters" and "share of m(Θ)".
* Latency and cost dashboard for the session: API calls made and saved, cost,
  time per question split into local and API time.
* Light and dark themes (Streamlit settings menu); charts follow the theme.
* Distributed setup: `evse-server` exposes the LLM and the NLI model over REST
  (`/sample`, `/nli`); setting `LLM_SERVER_URL` / `NLI_SERVER_URL` makes the
  assistant use them transparently.
* Interactive trade-off in the Evaluation tab: moving the threshold slider
  shows the hybrid accuracy, API calls and cost it would have produced on the
  50 questions.
* Command-line interface (`evse-ask`), useful as a demo fallback.
