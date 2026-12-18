"""Streamlit interface of the hybrid assistant.

    uv run streamlit run app.py                    # real models (Qwen2.5-3B + DeBERTa + Claude)
    EVSE_FAKE_MODELS=1 uv run streamlit run app.py # offline UI check with fake models

Tabs
  Ask        question -> final answer, who answered, EVSE / SE gauge, sampled
             answers with probabilities, clusters, frame of discernment, masses
  Dashboard  latency and cost of this session: API calls made and saved
  Evaluation results of the 50-question TriviaQA run, interactive trade-off
Light / dark mode: menu (top right) -> Settings -> Theme. Charts follow it.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from evse_assistant import viz
from evse_assistant.assistant import HybridAssistant, build_assistant
from evse_assistant.config import RESULTS_DIR, Settings
from evse_assistant.metrics import hybrid_outcome

st.set_page_config(page_title="Know When You Don't Know", page_icon="🧭", layout="wide")

FAKE = os.environ.get("EVSE_FAKE_MODELS") == "1"
SUMMARY_PATH = RESULTS_DIR / "main" / "summary.json"
PER_QUESTION_PATH = RESULTS_DIR / "main" / "per_question.json"


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


@st.cache_resource(show_spinner="Loading the local LLM and the NLI model (first run downloads them)...")
def load_assistant() -> HybridAssistant:
    settings = Settings.from_env()
    if FAKE:
        from evse_assistant.fake import FakeAPI, FakeLLM, FakeNLI

        return HybridAssistant(FakeLLM(), FakeNLI(), FakeAPI(), threshold=settings.threshold)
    return build_assistant(settings)


@st.cache_data
def load_summary():
    if SUMMARY_PATH.exists():
        return json.loads(SUMMARY_PATH.read_text())
    return None


settings = Settings.from_env()
summary = load_summary()
dark = is_dark()
if "history" not in st.session_state:
    st.session_state.history = []
if "question" not in st.session_state:
    st.session_state.question = ""

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Escalation threshold (bits)", 0.0, 3.0, float(round(settings.threshold, 3)), 0.01,
                          help="Questions whose score is above this go to the API model. "
                               "Default: the threshold chosen by the evaluation (Youden's J).")
    num_samples = st.slider("Number of samples M", 2, 10, settings.num_samples)
    gate = st.radio("Score used for the decision", ["evse", "se"], format_func=str.upper, horizontal=True)
    allow_api = st.toggle("Allow escalation to the API", value=True)
    st.divider()
    st.caption("Models")
    st.markdown(f"Local: `{settings.local_model if not FAKE else 'fake (offline mode)'}`  \n"
                f"NLI: `{settings.nli_model}`  \n"
                f"API: `{settings.api_model}` (effort {settings.api_effort})")
    if settings.llm_server_url or settings.nli_server_url:
        st.info(f"Distributed mode: LLM at {settings.llm_server_url or 'local'}, "
                f"NLI at {settings.nli_server_url or 'local'}")
    st.divider()
    st.caption("Demo questions")
    examples = []
    if summary and "demo_examples" in summary:
        examples = [("Confident", summary["demo_examples"]["confident"]["question"]),
                    ("Uncertain", summary["demo_examples"]["escalated"]["question"])]
    examples += [("Easy", "What is the capital of France?"),
                 ("Paper example", "Sir William Walton's 'Crown Imperial Coronation March' was written for whose coronation?")]
    for label, q in examples:
        if st.button(f"{label}: {q[:48]}{'…' if len(q) > 48 else ''}", width="stretch"):
            st.session_state.question = q
    st.divider()
    st.caption("Light / dark mode: ⋮ menu (top right) → Settings → Theme.")

st.title("Know When You Don't Know")
st.caption("A small local LLM answers, measures its own uncertainty with Evidential Semantic Entropy (EVSE), "
           "and hands the question to Claude when it is unsure.")
if FAKE:
    st.warning("Offline mode: fake models, for checking the interface only.")

tab_ask, tab_dash, tab_eval = st.tabs(["Ask", "Session dashboard", "Evaluation"])

# ---------------------------------------------------------------- ask
with tab_ask:
    with st.form("ask"):
        question = st.text_input("Your question", key="question", placeholder="e.g. Who painted the Mona Lisa?")
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted and question.strip():
        assistant = load_assistant()
        with st.spinner(f"Sampling {num_samples} answers and measuring uncertainty..."):
            response = assistant.ask(question, threshold=threshold, num_samples=num_samples,
                                     gate_score=gate, allow_api=allow_api)
        st.session_state.last = response
        st.session_state.history.append({
            "time": time.strftime("%H:%M:%S"),
            "question": response.question,
            "answer": response.final_answer,
            "answered_by": response.answered_by,
            "evse": response.local.evse,
            "se": response.local.se,
            "m_theta": response.local.unobserved_mass,
            "escalated": response.escalated,
            "local_s": response.timings.get("sampling_s", 0) + response.timings.get("nli_scoring_s", 0),
            "api_s": response.timings.get("api_s", 0.0),
            "total_s": response.timings.get("total_s", 0.0),
            "cost_usd": response.cost_usd,
        })

    response = st.session_state.get("last")
    if response is not None:
        res = response.local
        light, color = viz.level(response.score, response.threshold)
        who = "Claude (API)" if response.answered_by == "api" else "Local model"
        st.markdown(
            f"<div style='border-left: 6px solid {color}; padding: 0.6rem 1rem; border-radius: 6px; "
            f"background: {color}22'><div style='font-size: 0.85rem; opacity: 0.8'>Answered by "
            f"<b>{who}</b></div><div style='font-size: 1.6rem; font-weight: 600'>{response.final_answer}</div>"
            f"</div>", unsafe_allow_html=True)
        if response.escalated:
            reason = (f"{response.gate_score.upper()} = {response.score:.2f} bits is above the threshold "
                      f"{response.threshold:.2f}: the local model is uncertain")
            if response.api:
                st.info(f"Escalated. {reason}, so Claude answered. The local answer was "
                        f"**{res.best_answer}**.")
            else:
                st.warning(f"{reason}, but the API could not be used ({response.api_error}). "
                           "Showing the local answer.")
        else:
            st.success(f"Kept local: {response.gate_score.upper()} = {response.score:.2f} bits ≤ threshold "
                       f"{response.threshold:.2f}.")

        col_g, col_m = st.columns([1, 1])
        with col_g:
            st.plotly_chart(viz.gauge(response.score, response.threshold,
                                      f"{response.gate_score.upper()} (bits)", dark), width="stretch")
        with col_m:
            a, b = st.columns(2)
            a.metric("EVSE", f"{res.evse:.3f} bits")
            b.metric("SE", f"{res.se:.3f} bits")
            a.metric("Unobserved mass m(Θ)", f"{res.unobserved_mass:.3f}")
            b.metric("Clusters", f"{res.frame.n_clusters} ({sum(r['vague'] for r in res.clusters_table())} vague)")
            t = response.timings
            st.caption(f"Local: {t.get('sampling_s', 0):.2f} s sampling + {t.get('nli_scoring_s', 0):.2f} s NLI"
                       + (f" · API: {t['api_s']:.2f} s, ${response.cost_usd:.5f}" if "api_s" in t else ""))

        st.subheader(f"The {len(res.samples)} sampled answers")
        cluster_of = dict(zip(res.frame.answers, res.frame.cluster_of))
        st.dataframe(pd.DataFrame([{
            "answer": s.text,
            "p(s|x)": s.prob,
            "log p": s.logprob,
            "tokens (incl. EOS)": len(s.token_logprobs),
            "cluster": cluster_of[s.text] + 1,
        } for s in res.samples]), hide_index=True, width="stretch",
            column_config={"p(s|x)": st.column_config.NumberColumn(format="%.4f"),
                           "log p": st.column_config.NumberColumn(format="%.3f")})
        st.caption("Each distinct answer counts once in the masses: its probability is that of the string, "
                   "not of the draw.")

        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader("Frame of discernment")
            st.graphviz_chart(viz.hierarchy_dot(res, dark), width="stretch")
            st.caption("Orange = vague cluster covering several elements. Dashed = elements no answer named "
                       "exactly (filling element, unobserved tail).")
        with c2:
            st.subheader("Masses")
            st.plotly_chart(viz.mass_figure(res, dark), width="stretch")
        st.subheader("Pignistic probability BetP")
        st.plotly_chart(viz.betp_figure(res, dark), width="stretch")
        st.caption("EVSE is the entropy of these bars. The grey part is m(Θ) spread evenly over all elements: "
                   "the more probability the model left unobserved, the flatter the bars and the higher EVSE.")

        if response.api:
            with st.expander("API call details"):
                st.json(response.api.to_dict())
        with st.expander("Raw result (JSON)"):
            st.json(response.to_dict())

# ---------------------------------------------------------------- dashboard
with tab_dash:
    history = st.session_state.history
    if not history:
        st.info("Ask a few questions: latency and cost of the session will show up here.")
    else:
        df = pd.DataFrame(history)
        n = len(df)
        calls = int((df["answered_by"] == "api").sum())
        mean_api_cost = df.loc[df["answered_by"] == "api", "cost_usd"].mean() if calls else 0.0
        a, b, c, d = st.columns(4)
        a.metric("Questions", n)
        b.metric("API calls", calls, f"{n - calls} saved", delta_color="normal")
        c.metric("Total API cost", f"${df['cost_usd'].sum():.4f}",
                 f"~${mean_api_cost * n:.4f} if every question went to the API" if calls else None,
                 delta_color="off")
        d.metric("Mean latency", f"{df['total_s'].mean():.2f} s")
        fig = go.Figure()
        fig.add_bar(x=df.index + 1, y=df["local_s"], name="local (sampling + NLI)", marker_color=viz.BLUE)
        fig.add_bar(x=df.index + 1, y=df["api_s"], name="API", marker_color=viz.ORANGE)
        fig.update_layout(barmode="stack", xaxis_title="question #", yaxis_title="seconds", height=300,
                          template="plotly_dark" if dark else "plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                          margin=dict(l=10, r=10, t=10, b=40))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"evse": st.column_config.NumberColumn(format="%.3f"),
                                    "se": st.column_config.NumberColumn(format="%.3f"),
                                    "m_theta": st.column_config.NumberColumn(format="%.3f"),
                                    "cost_usd": st.column_config.NumberColumn(format="$%.5f")})
        if st.button("Clear session"):
            st.session_state.history = []
            st.rerun()

# ---------------------------------------------------------------- evaluation
with tab_eval:
    if summary is None:
        st.info("No evaluation yet. Run `uv run python scripts/run_eval.py`.")
    else:
        m5 = summary["by_m"]["5"]
        st.markdown(f"**{summary['n_questions']} TriviaQA questions**, local model `{summary['local_model']}`, "
                    f"API model `{summary['api_model']}`.")
        a, b, c, d = st.columns(4)
        a.metric("AUROC EVSE", f"{m5['auroc_evse']:.3f}")
        b.metric("AUROC SE", f"{m5['auroc_se']:.3f}")
        c.metric("Local accuracy", f"{m5['local_accuracy']:.0%}")
        if "api_accuracy" in summary:
            d.metric("API accuracy", f"{summary['api_accuracy']:.0%}")

        if "tradeoff" in summary and PER_QUESTION_PATH.exists():
            records = json.loads(PER_QUESTION_PATH.read_text())
            scores = [r["m5"][gate] for r in records]
            local_ok = [r["m5"]["correct"] for r in records]
            api_ok = [r["api"]["correct"] for r in records]
            costs = [r["api"]["cost_usd"] for r in records]
            now = hybrid_outcome(scores, local_ok, api_ok, costs, threshold)
            st.subheader("Accuracy / cost trade-off at the sidebar threshold")
            a, b, c = st.columns(3)
            a.metric("Hybrid accuracy", f"{now['accuracy']:.0%}")
            b.metric("API calls", f"{now['api_calls']} / {len(records)}", f"{now['api_calls_saved']} saved")
            c.metric("API cost", f"${now['cost_usd']:.4f}")
            fig = go.Figure()
            for name, color in (("evse", viz.BLUE), ("se", viz.RED)):
                curve = summary["tradeoff"][name]
                fig.add_scatter(x=[p["api_call_rate"] * 100 for p in curve], y=[p["accuracy"] * 100 for p in curve],
                                mode="lines", line_shape="hv", name=f"gate on {name.upper()}", line_color=color)
            fig.add_scatter(x=[0, 100], y=[m5["local_accuracy"] * 100, summary["api_accuracy"] * 100],
                            mode="lines", line_dash="dash", line_color="#8b949e", name="random gate")
            fig.add_scatter(x=[now["api_call_rate"] * 100], y=[now["accuracy"] * 100], mode="markers",
                            marker=dict(size=12, color="black" if not dark else "white"), name="current threshold")
            fig.update_layout(xaxis_title="questions escalated (%)", yaxis_title="accuracy (%)", height=380,
                              template="plotly_dark" if dark else "plotly_white", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")

        figures = [p for p in ["roc.png", "score_distributions.png", "tradeoff.png", "m_study.png"]
                   if (RESULTS_DIR / "main" / p).exists()]
        cols = st.columns(2)
        for i, p in enumerate(figures):
            cols[i % 2].image(str(RESULTS_DIR / "main" / p), width="stretch")
        md = RESULTS_DIR / "main" / "summary.md"
        if md.exists():
            with st.expander("Full evaluation summary"):
                st.markdown(md.read_text())
