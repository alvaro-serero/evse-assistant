# Live demo script (5 minutes)

The demo uses the real models (Qwen2.5-3B-Instruct + DeBERTa-large-MNLI on
the laptop, Claude Opus 5.5 through the API). The numbers below come from our
runs; live values can differ slightly because the answers are sampled.

## Before the jury arrives (10 minutes before)

1. Plug in the laptop and close heavy apps (Chrome tabs, Ollama models:
   `ollama ps`, then `ollama stop <model>`). The two models need about 8 GB of
   memory.
2. Check the API key is set: `grep -c '^ANTHROPIC_API_KEY=.' .env` must print 1.
3. Start the app:

   ```bash
   uv run streamlit run app.py
   ```

   and open http://localhost:8501.
4. **Pre-load the models**: ask "What is the capital of France?" once. The
   first question loads both models (about 15 s); after that each question
   takes 1-2 s (kept local) or about 5 s (escalated). Expected: "The capital
   of France is Paris.", kept local, EVSE close to 0.
5. Click **Clear session** in the Session dashboard tab, so the dashboard only
   shows the demo questions.
6. Check the sidebar: threshold **2.27 bits** (the one chosen by the
   evaluation), M = 5, score EVSE, escalation allowed.

## The demo

### 0. The idea (30 s)

"A 3-billion-parameter model runs on this laptop. It answers, measures how
sure it is with Evidential Semantic Entropy, and only asks Claude when it is
unsure. On our 50 test questions that keeps half of the questions on the
laptop and gets 86% instead of 52%."

### 1. Confident question, stays local (1 min 15 s)

Sidebar → demo question **Confident**: "The Suez Canal joins the Red Sea and
which other body of water?" → Ask.

Expected: **"The Suez Canal joins the Red Sea and the Mediterranean Sea."**,
answered by the **local model**, green box "Kept local: EVSE = 0.16 bits ≤
threshold 2.27", about 2 s.

Point at:

* **Gauge**: the needle is in the green zone, far below the threshold line.
* **Sampled answers**: the 5 samples are the same sentence, each with a high
  probability (about 0.95: the model is sure of every token, including the
  end-of-sequence token).
* **Clusters**: one cluster, so SE = 0.
* **Masses**: almost all the mass is on that cluster; the unobserved mass
  m(Θ) is only 0.05.
* **BetP**: one tall bar. EVSE is the entropy of these bars, so it is low
  (0.16 bits).

### 2. Uncertain question, escalated to Claude (1 min 30 s)

Sidebar → demo question **Uncertain**: "What were Benjy and Laska, which were
sent into space in 1958?" → Ask.

Expected: answered by **Claude (API)**: **"Mice"** (correct). Blue box
"Escalated. EVSE = 2.58 bits is above the threshold 2.27". The local model's
answer is shown too (in our runs: "dogs", "cats", "Norwegian Elkhounds"...:
all wrong). About 5 s, cost about $0.003.

Point at:

* **Sampled answers**: 5 different stories, each with a tiny probability.
  The model is making it up.
* **Masses**: the observed answers carry almost nothing; **m(Θ) ≈ 1.00**: the
  model's probability is on answers it never produced.
* **BetP**: flat. m(Θ) is spread evenly over all elements of the frame, so no
  answer stands out. EVSE = 2.58 bits, the maximum for 6 elements
  (log2 6).
* **Compare with SE**: SE is only about 0.4-0.6 bits here. Some samples say
  the same thing ("dogs"), and SE only looks at how the observed answers
  agree. EVSE also sees that all of them are improbable. That is the paper's
  point and why EVSE detects this hallucination.
* Open **API call details**: model, tokens, cost.

### 3. The threshold slider (45 s)

* Drag the threshold **up to 2.60** and ask the uncertain question again: it
  now stays local and the wrong "dogs / cats" answer is returned. Too high =
  hallucinations get through.
* Drag it **down to 0.10** and ask the Suez question again: now even this
  easy question goes to Claude. Too low = we pay for answers the laptop
  already had right.
* Put it back to **2.27**: "this value maximises Youden's J on our 50
  questions."

### 4. Evaluation tab (45 s)

* AUROC: **EVSE 0.846 vs SE 0.752** (50 questions, so the confidence
  intervals are wide: [0.73, 0.95] vs [0.60, 0.88]).
* Trade-off at the sidebar threshold (2.27): **86% accuracy, 25 / 50 API
  calls, $0.030**, against 52% for the laptop alone and 94% for always using
  Claude ($0.051). Move the slider to show the curve: at 1.47 bits the hybrid
  already reaches 94% with 36 calls.
* Mention the honest number: the leave-one-out hybrid accuracy is 76%.

### 5. Session dashboard tab (15 s)

The questions just asked: who answered each one, EVSE, latency, API calls made
and saved, total cost of the demo (well under one cent).

## Backup plan

* **No network / API down**: the app still answers locally and shows a
  yellow warning "the API could not be used". Say it, and show the local
  answer and the uncertainty, which is the core of the project.
* **Laptop too slow or models won't load**: offline mode with fake models,
  to show the interface:

  ```bash
  EVSE_FAKE_MODELS=1 uv run streamlit run app.py
  ```

  Then show the real numbers in the Evaluation tab (it reads
  `results/main/`) and the figures in `results/main/` (`roc.png`,
  `tradeoff.png`, `score_distributions.png`, `m_study.png`).
* **Everything fails**: take screenshots of steps 1-4 before the defense and
  keep them in the slides.
