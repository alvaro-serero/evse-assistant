# Know When You Don't Know

**A hybrid local / API assistant that detects its own hallucinations.**
ESILV, MESIIN594526 Generative AI, final project.

A small LLM running on the laptop answers each question and measures its own
uncertainty with **Evidential Semantic Entropy (EVSE)** (Kunitomo-Jacquin et
al., EACL 2026). If it is confident, its answer is returned. If it is
uncertain, the question is escalated to **Claude** through the Anthropic API.

| | |
| --- | --- |
| Team | Alvaro SERERO, Leo WINTER |
| TD group | A5 DIA5, CDOF4 |
| Local LLM | `Qwen/Qwen2.5-3B-Instruct`, 3.09B parameters, float16, Hugging Face transformers on the Apple GPU (MPS) |
| NLI model | `microsoft/deberta-large-mnli` (about 0.4B parameters) |
| API LLM | Claude Opus 5.5 (`claude-opus-5-5`), effort "low" |
| Judge (extension) | Claude Haiku 5.5 (`claude-haiku-5-5`) |

## How it works

```
question ─► local LLM samples M = 5 short answers + their probabilities (EOS included)   Step 1
         ─► DeBERTa NLI groups answers by meaning, finds vague ones                       Step 2
         ─► frame of discernment Θ + masses, m(Θ) = probability of unseen answers         Steps 3-4
         ─► pignistic probability → EVSE (and SE for comparison)                          Step 5
         ─► EVSE ≤ threshold ? local answer : Claude's answer
```

Details: [docs/01-theory.md](docs/01-theory.md) (the maths in short),
[docs/02-design.md](docs/02-design.md) (code ↔ paper, design decisions),
[docs/03-evaluation.md](docs/03-evaluation.md) (evaluation method),
[docs/04-demo.md](docs/04-demo.md) (live demo script).

## Setup

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), about 9 GB of
disk for the two models (downloaded automatically on first use), an Anthropic
API key.

```bash
git clone <this repo> && cd evse-assistant
uv sync                          # creates .venv and installs everything
cp .env.example .env             # then put your key in .env: ANTHROPIC_API_KEY=sk-ant-...
uv run pytest -q                 # 30 offline tests, incl. the 1.83 / 2.20 / 1.55 sanity check
```

`.env` is git-ignored: the API key is never committed.

## Run the demo

```bash
uv run streamlit run app.py
```

Open http://localhost:8501. The first question takes about a minute while the
models load; then each question takes a few seconds. The sidebar has the
threshold, M, the score used for the gate, and demo questions. Tabs:

* **Ask**: final answer and who produced it, EVSE / SE gauge, the M sampled
  answers with their probabilities, clusters, frame of discernment, masses and
  pignistic probability.
* **Session dashboard**: latency and cost, API calls made and saved.
* **Evaluation**: the TriviaQA results, with an interactive trade-off.

Command line alternative: `uv run evse-ask "Who wrote the opera Carmen?"`.
Interface check without models: `EVSE_FAKE_MODELS=1 uv run streamlit run app.py`.

## Run the evaluation

```bash
uv run python scripts/prepare_data.py    # once: picks the 50 questions (already in data/)
uv run python scripts/run_eval.py        # samples, scores, asks Claude, judges, analyses
```

Everything is cached in `cache/`: re-running costs nothing. Results go to
`results/main/` and the chosen threshold to `results/threshold.json`.

<!-- RESULTS:START -->
## Results

50 TriviaQA questions, local model Qwen2.5-3B-Instruct, M = 5 samples,
correctness by string matching. Every number below comes from
`results/main/summary.json` (full write-up: [results/main/summary.md](results/main/summary.md),
per-question data: `results/main/per_question.csv`).

### Headline

| | Value |
| --- | --- |
| Local model only: accuracy | **52%** (26 / 50) |
| Claude Opus 5.5 only: accuracy | **94%** (47 / 50) |
| Hybrid at the chosen threshold: accuracy | **86%** (43 / 50) |
| Share of questions escalated to Claude | **50%** (25 / 50) |
| AUROC of EVSE (detecting wrong local answers) | **0.846**, 95% CI [0.73, 0.95] |
| AUROC of SE | **0.752**, 95% CI [0.60, 0.88] |
| API cost for the 50 questions: hybrid vs always-Claude | **$0.030** vs **$0.051** (-40%) |

EVSE separates wrong answers from correct ones better than SE on these 50
questions (0.85 vs 0.75), in the same direction as the paper. But 50 questions
is a small sample: the two confidence intervals overlap a lot, so this
difference is suggestive, not statistically established.

![ROC curves of EVSE and SE](results/main/roc.png)

Wrong answers pile up at the top of the EVSE scale (mean 2.33 bits, against
1.48 bits for correct answers). Many wrong answers have SE close to 0: the
model repeats the same wrong answer, but each time with a low probability.
SE only sees that the answers agree; EVSE also sees the large unobserved mass
m(Θ) (0.75 on average) and stays high.

![Score distributions](results/main/score_distributions.png)

### Chosen threshold

**Escalate if EVSE > 2.27 bits.** The threshold maximises Youden's J =
TPR − FPR on the ROC curve of EVSE (J = 0.56; method in
[docs/03-evaluation.md](docs/03-evaluation.md)). At this threshold the API
fixes 17 wrong local answers and breaks none, and 25 of the 50 API calls are
saved. Saved in `results/threshold.json`, used by default by the app.

The threshold is chosen on the same 50 questions it is evaluated on, so 86% is
optimistic. The leave-one-out estimate (threshold chosen on the 49 other
questions, applied to the held-out one) is **76%**, which is a fairer number
for new questions.

### Extension: accuracy / cost trade-off

For every possible threshold we compute what the hybrid system would score and
cost, using Claude's cached answer to each question.

![Accuracy / cost trade-off](results/main/tradeoff.png)

| Escalate if EVSE > | API calls | Hybrid accuracy | API cost (USD) |
| --- | --- | --- | --- |
| never (local only) | 0 | 52% | 0 |
| 2.40 bits | 16 | 76% | 0.020 |
| **2.27 bits (chosen)** | **25** | **86%** | **0.030** |
| 2.00 bits | 27 | 86% | 0.031 |
| 1.47 bits | 36 | 94% | 0.042 |
| always (Claude only) | 50 | 94% | 0.051 |

* Sending only the 25 most uncertain questions to Claude gives 17 of the 21
  extra correct answers that always using Claude gives (+34 of +42 points),
  for 60% of the cost. A random gate with the same 25 calls would reach only
  73%.
* From 36 escalations (EVSE > 1.47 bits) the hybrid system already matches
  Claude alone (94%): keeping the 14 most confident questions local costs no
  accuracy at all.
* Area under the accuracy-vs-calls curve (higher is better): **EVSE 0.808,
  SE 0.805, random gate 0.730**. Both entropy gates are clearly better than
  random. Over the whole curve EVSE and SE are almost tied, even though EVSE
  has the better AUROC: SE is better at very low escalation rates, EVSE in
  the middle of the curve, where our threshold sits. At its own Youden
  threshold, the SE gate reaches 82% with 22 calls.
* The dollar amounts are tiny because TriviaQA answers are short (Claude Opus
  5.5, effort "low", about $0.001 per question). For a product with long
  answers the same 40-50% saving would matter much more.

### Extension: influence of the number of samples M

10 answers sampled once per question; EVSE and SE computed on the first 3, 5
and 10.

| M | AUROC EVSE [95% CI] | AUROC SE [95% CI] | Local accuracy |
| --- | --- | --- | --- |
| 3 | 0.851 [0.74, 0.95] | 0.759 [0.61, 0.88] | 50% |
| 5 | 0.846 [0.73, 0.95] | 0.752 [0.60, 0.88] | 52% |
| 10 | 0.924 [0.84, 0.98] | 0.862 [0.74, 0.96] | 56% |

![Influence of M](results/main/m_study.png)

EVSE is better than SE for every M. Going from 5 to 10 samples improves both
scores, but doubles the sampling time. EVSE with M = 3 is already about as
good as EVSE with 5, and better than SE with 5. (The local answer is the most
probable cluster, so it can change with M; that is why the accuracy changes
slightly too.)

### Extension: Claude as a judge

Claude Haiku 5.5 judged every local answer against the references.

* Local accuracy: 52% by string matching, 50% by the judge. They agree on 47
  of 50 questions (94%), **Cohen's kappa 0.88** (almost perfect agreement).
* AUROC with the judge's labels: EVSE 0.882, SE 0.779. The ranking of the
  two scores is the same under both labelings.
* The three disagreements show that each method makes mistakes:
  "Fulham play their home games at Craven Cottage" is right but does not match
  the reference "Fulham FC" (string matching too strict); "John Simon Ritchie
  was better known by the name Johnny Cash" is wrong, but string matching
  accepts it because the answer repeats "John Simon Ritchie", which is one of
  the reference aliases (string matching too lenient); and the judge rejected
  "Germany defeated Argentina", which is correct (judge mistake).
* The judge rates Claude's own answers 96% correct (94% by string matching).

### Latency and model size

| Stage | Time | Model |
| --- | --- | --- |
| Local sampling, 10 answers (evaluation) | 2.9 s per question | Qwen2.5-3B-Instruct, 3.09B parameters, float16, Apple M3 Pro GPU |
| NLI clustering + EVSE / SE | 0.5 s per question | DeBERTa-large-MNLI, about 0.4B parameters |
| Claude API call | 1.2 s per call | Claude Opus 5.5 |
| End-to-end in the app (M = 5) | 1-2 s kept local, about 5.5 s escalated | |

The NLI time is from the first, uncached run; later runs reuse cached NLI
labels, which is why `summary.md` shows 0.00 s for it. Loading the two models
takes about 15 s once per session.

### Extension: second local model

Same 50 questions, same pipeline, threshold chosen by Youden's J for each
model (`results/phi35/summary.md`).

| Local model | Local accuracy | AUROC EVSE | AUROC SE | Threshold | Hybrid accuracy | API calls |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen2.5-3B-Instruct (3.09B) | 52% | 0.846 [0.73, 0.95] | 0.752 [0.60, 0.88] | 2.27 bits | 86% | 25 |
| microsoft/Phi-3.5-mini-instruct (3.82B) | 56% | 0.893 [0.79, 0.97] | 0.786 [0.64, 0.91] | 2.30 bits | 82% | 16 |

Phi-3.5 is slightly more accurate and its uncertainty is easier to read (EVSE
AUROC 0.89, leave-one-out hybrid accuracy 82%). Its threshold escalates fewer
questions (16 instead of 25), which gives a cheaper but slightly less accurate
hybrid ($0.026 vs $0.030). Phi-3.5 is also faster here (1.9 s for 10 samples)
but needs more memory (7.6 GB vs 6 GB in float16). EVSE beats SE for both
models, which suggests the result is not specific to Qwen. We keep Qwen as the
default local model; switching is one setting (`LOCAL_MODEL`).

### Total API cost of the evaluation

About **$0.06** in all: $0.051 for Claude Opus 5.5 on the 50 questions
(answers are cached and shared by both local models), plus a few cents at most
for the Claude Haiku judge calls.
<!-- RESULTS:END -->

## What we implemented

Mandatory parts (brief requirements 1-5): local LLM with token log-probs,
M = 5 samples with the brief's prompt, EVSE and SE with the sanity check,
escalation to Claude above a threshold, web interface, 50-question TriviaQA
evaluation with AUROC and a justified threshold.

Extensions (2 students: one required):

1. **Accuracy / cost trade-off of escalation** (our required extension): API
   calls saved, accuracy gained or lost and dollar cost for every threshold,
   compared with an SE gate and a random gate.
2. Influence of the number of samples M (3, 5, 10).
3. Claude as a judge, compared with string matching.
4. Comparison of two local LLMs (Qwen2.5-3B and Phi-3.5-mini).

Bonus features: uncertainty gauge (green / orange / red), visualisation of the
clusters, of the frame of discernment and of the unobserved mass m(Θ),
latency and cost dashboard, light / dark theme, distributed REST setup for the
LLM and NLI models, interactive threshold trade-off, CLI.

## Project structure

```
app.py                      Streamlit interface
src/evse_assistant/
  local_llm.py              Step 1: sampling loop with exact token log-probs (EOS included)
  nli.py                    Step 2: DeBERTa-MNLI entailment judge
  frame.py                  Steps 2-4: clusters, is-a hierarchy, frame of discernment, masses
  evidence.py               Step 5: pignistic probability, EVSE, SE
  uncertainty.py            glue: samples + NLI -> scores
  assistant.py              the hybrid assistant (gate + escalation)
  api_llm.py                Claude: escalation answers and judge
  metrics.py                correctness, AUROC, Youden threshold, trade-off
  evaluation.py             TriviaQA evaluation and figures
  cache.py                  JSON caches on disk
  viz.py                    charts for the UI
  server.py, remote.py      distributed mode (REST)
  cli.py                    command line
  config.py                 settings from .env
  fake.py                   offline stand-ins for tests
scripts/                    prepare_data, run_eval, compare_models, crosscheck_reference
tests/                      sanity check, frame, metrics, sampling loop, assistant, evaluation, server
data/triviaqa_50.json       the 50 evaluation questions
results/                    evaluation outputs and figures
docs/                       theory, design, evaluation method, demo script
```

## Generative AI usage statement

We used **Claude** (Anthropic; model Claude Opus 5.5, through claude.ai) as a
coding and learning assistant during this project, for:

* **understanding the paper**: explanations of entropy, semantic entropy,
  evidence theory, the pignistic transformation and EVSE, with worked examples;
* **design**: choice of models and libraries, architecture, threshold rule,
  evaluation protocol;
* **code writing**: most of the code in `src/`, `scripts/`, `tests/` and
  `app.py` was generated with Claude, then read, run and checked by us. The
  EVSE computation (Steps 2-5) was adapted from the authors' public code and
  checked against it;
* **debugging and testing**: the unit tests and the cross-check against the
  authors' implementation;
* **documentation**: drafts of this README and of the files in `docs/`.

Claude is also part of the system itself: Claude Opus 5.5 is the escalation
model and Claude Haiku 5.5 the judge in the extension. All results come from
running the code; none were written by hand.

## References

* L. Kunitomo-Jacquin, E. Marrese-Taylor, K. Fukuda, M. Hamasaki. *Evidential
  Semantic Entropy for LLM Uncertainty Quantification.* EACL 2026,
  pp. 7107-7122. Code: https://github.com/lucieK-J/EvidentialSemanticEntropy
* S. Farquhar, J. Kossen, L. Kuhn, Y. Gal. *Detecting hallucinations in large
  language models using semantic entropy.* Nature, 2024.
* M. Joshi et al. *TriviaQA.* ACL 2017.
