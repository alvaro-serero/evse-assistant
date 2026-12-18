"""Mini-evaluation on TriviaQA (brief requirement 5) and the extensions.

Pipeline (each stage is cached on disk, so re-running costs nothing):

1. collect():  for each of the 50 questions
     * sample MAX_M = 10 answers once from the local LLM (we reuse the first
       3 / 5 / 10 for the "influence of M" study; M = 5 is the main setting),
     * score EVSE and SE for each M,
     * check the local answer against the TriviaQA aliases (string matching),
     * get Claude's answer (needed to measure what escalation gains),
     * optionally ask Claude Haiku to judge both answers (LLM-as-judge).
2. analyze():  AUROC of EVSE and SE (+ bootstrap 95% CI), ROC curves, the
     escalation threshold (Youden's J), the accuracy / cost trade-off curve,
     the M study, the judge comparison, and figures for the report.
"""

from __future__ import annotations

import json
import logging
import random
import statistics
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from . import metrics
from .cache import CachedNLI, JsonCache, make_key
from .uncertainty import Sample, score_samples

log = logging.getLogger(__name__)

MAX_M = 10
M_VALUES = (3, 5, 10)
MAIN_M = 5


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def prepare_triviaqa(out_path: Path, n: int = 50, seed: int = 42, pool: int = 2000) -> list[dict]:
    """Pick `n` random questions from the first `pool` of the TriviaQA validation split.

    We stream the dataset (no full download), draw a fixed random subset with a
    seed, and save it as JSON so every run, and every teammate, uses the same 50.
    """
    from datasets import load_dataset

    stream = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation", streaming=True)
    rows = []
    for i, row in enumerate(stream):
        if i >= pool:
            break
        answer = row["answer"]
        aliases = list(dict.fromkeys([answer["value"], *answer["aliases"], *answer["normalized_aliases"]]))
        rows.append({"id": row["question_id"], "question": row["question"],
                     "answer": answer["value"], "aliases": aliases})
    chosen = random.Random(seed).sample(rows, n)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(chosen, indent=1, ensure_ascii=False), encoding="utf-8")
    return chosen


def load_questions(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def question_seed(qid: str) -> int:
    return int(make_key(qid)[:8], 16)


# ---------------------------------------------------------------------------
# Stage 1: collect
# ---------------------------------------------------------------------------

def collect(questions: Iterable[dict], llm, nli, cache_dir: Path, api=None, judge=None,
            max_new_tokens: int = 32, model_tag: str = "local") -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sample_cache = JsonCache(cache_dir / f"samples_{model_tag}.json")
    nli_cache = CachedNLI(nli, JsonCache(cache_dir / "nli.json"))
    api_cache = JsonCache(cache_dir / "api.json")
    judge_cache = JsonCache(cache_dir / "judge.json")
    records = []
    questions = list(questions)

    for k, q in enumerate(questions, 1):
        question, aliases = q["question"], q["aliases"]
        record = {"id": q["id"], "question": question, "reference": q["answer"], "aliases": aliases}

        # Local samples (cached): M_max answers once, subsets for smaller M.
        key = make_key(model_tag, q["id"], MAX_M, max_new_tokens)
        if key in sample_cache:
            cached = sample_cache.get(key)
            samples = [Sample.from_dict(s) for s in cached["samples"]]
            record["sampling_s"] = cached["sampling_s"]
        else:
            t = time.perf_counter()
            samples = llm.sample(question, num_samples=MAX_M, max_new_tokens=max_new_tokens,
                                 seed=question_seed(q["id"]))
            record["sampling_s"] = time.perf_counter() - t
            sample_cache.set(key, {"samples": [s.to_dict() for s in samples],
                                   "sampling_s": record["sampling_s"]})

        t = time.perf_counter()
        for m in M_VALUES:
            result = score_samples(question, samples[:m], nli_cache)
            record[f"m{m}"] = {
                "evse": result.evse,
                "se": result.se,
                "unobserved_mass": result.unobserved_mass,
                "n_clusters": result.frame.n_clusters,
                "n_vague": sum(len(s) > 1 for s in result.frame.cluster_sets),
                "answer": result.best_answer,
                "correct": metrics.is_correct(result.best_answer, aliases),
            }
            if m == MAIN_M:
                record["detail"] = result.to_dict()
        record["nli_scoring_s"] = time.perf_counter() - t

        # Claude's answer for every question (cached), to know what escalation would give.
        if api is not None:
            akey = make_key(api.model, question)
            if akey not in api_cache:
                api_cache.set(akey, api.answer(question).to_dict())
            record["api"] = api_cache.get(akey)
            record["api"]["correct"] = metrics.is_correct(record["api"]["text"], aliases)

        # LLM-as-judge (extension), for the local M=5 answer and for Claude's answer.
        if judge is not None:
            for name, answer in (("local", record[f"m{MAIN_M}"]["answer"]),
                                 ("api", record.get("api", {}).get("text"))):
                if answer is None:
                    continue
                jkey = make_key(judge.model, question, answer)
                if jkey not in judge_cache:
                    judge_cache.set(jkey, bool(judge.is_correct(question, aliases, answer)))
                record[f"judge_{name}"] = judge_cache.get(jkey)

        records.append(record)
        log.info("[%d/%d] EVSE=%.2f SE=%.2f correct=%s | %s -> %s", k, len(questions),
                 record[f"m{MAIN_M}"]["evse"], record[f"m{MAIN_M}"]["se"],
                 record[f"m{MAIN_M}"]["correct"], question[:60], record[f"m{MAIN_M}"]["answer"])
    return records


# ---------------------------------------------------------------------------
# Stage 2: analyze
# ---------------------------------------------------------------------------

def _scores(records, m, name):
    return [r[f"m{m}"][name] for r in records]


def _wrong(records, m):
    return [0 if r[f"m{m}"]["correct"] else 1 for r in records]


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    observed = float((a == b).mean())
    expected = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def analyze(records: list[dict], out_dir: Path, model_name: str = "", api_model: str = "") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(records)
    summary: dict = {"n_questions": n, "local_model": model_name, "api_model": api_model}

    # Accuracy and AUROC for each M.
    summary["by_m"] = {}
    for m in M_VALUES:
        wrong = _wrong(records, m)
        row = {"local_accuracy": 1 - float(np.mean(wrong))}
        for name in ("evse", "se"):
            scores = _scores(records, m, name)
            row[f"auroc_{name}"] = metrics.auroc(scores, wrong)
            row[f"auroc_{name}_ci95"] = metrics.bootstrap_auroc_ci(scores, wrong)
        summary["by_m"][str(m)] = row

    main = summary["by_m"][str(MAIN_M)]
    wrong = _wrong(records, MAIN_M)
    local_correct = [not w for w in wrong]
    evse_scores = _scores(records, MAIN_M, "evse")
    se_scores = _scores(records, MAIN_M, "se")
    summary["mean_unobserved_mass"] = float(np.mean(_scores(records, MAIN_M, "unobserved_mass")))
    summary["mean_evse_correct"] = float(np.mean([s for s, w in zip(evse_scores, wrong) if not w] or [np.nan]))
    summary["mean_evse_wrong"] = float(np.mean([s for s, w in zip(evse_scores, wrong) if w] or [np.nan]))

    # Threshold: Youden's J on the EVSE ROC curve.
    tau, j = metrics.youden_threshold(evse_scores, wrong)
    tau_se, j_se = metrics.youden_threshold(se_scores, wrong)
    summary["threshold"] = {"evse": tau, "youden_j_evse": j, "se": tau_se, "youden_j_se": j_se,
                            "rule": "Youden's J = TPR - FPR maximised on the ROC of EVSE (M=5)"}

    # Latency.
    summary["latency_s"] = {
        "local_sampling_mean": statistics.mean(r["sampling_s"] for r in records),
        "local_scoring_mean": statistics.mean(r["nli_scoring_s"] for r in records) / len(M_VALUES),
    }

    # Extension: accuracy / cost trade-off (needs Claude's answers).
    if all("api" in r for r in records):
        api_correct = [r["api"]["correct"] for r in records]
        api_cost = [r["api"]["cost_usd"] for r in records]
        summary["api_accuracy"] = float(np.mean(api_correct))
        summary["api_cost_all_usd"] = float(np.sum(api_cost))
        summary["latency_s"]["api_mean"] = statistics.mean(r["api"]["latency_s"] for r in records)
        curves = {name: metrics.tradeoff_curve(_scores(records, MAIN_M, name), local_correct, api_correct, api_cost)
                  for name in ("evse", "se")}
        summary["tradeoff"] = curves
        summary["at_threshold"] = metrics.hybrid_outcome(evse_scores, local_correct, api_correct, api_cost, tau)
        summary["at_threshold_se"] = metrics.hybrid_outcome(se_scores, local_correct, api_correct, api_cost, tau_se)
        summary["random_gate_accuracy_same_rate"] = metrics.random_gate_accuracy(
            local_correct, api_correct, summary["at_threshold"]["api_call_rate"])
        summary["loo_hybrid_accuracy"] = metrics.loo_hybrid_accuracy(evse_scores, local_correct, api_correct)
        # Area under the accuracy-vs-call-rate curve: higher = better gate.
        for name, curve in curves.items():
            xs = [c["api_call_rate"] for c in curve][::-1]
            ys = [c["accuracy"] for c in curve][::-1]
            summary[f"tradeoff_area_{name}"] = float(np.trapezoid(ys, xs)) if len(xs) > 1 else float("nan")

    # Extension: LLM-as-judge vs string matching.
    if all("judge_local" in r for r in records):
        judge_correct = [bool(r["judge_local"]) for r in records]
        judge_wrong = [0 if c else 1 for c in judge_correct]
        summary["judge"] = {
            "local_accuracy_string": float(np.mean(local_correct)),
            "local_accuracy_judge": float(np.mean(judge_correct)),
            "agreement": float(np.mean([a == b for a, b in zip(judge_correct, local_correct)])),
            "cohen_kappa": cohen_kappa(judge_correct, local_correct),
            "auroc_evse_judge_labels": metrics.auroc(evse_scores, judge_wrong),
            "auroc_se_judge_labels": metrics.auroc(se_scores, judge_wrong),
            "disagreements": [{"question": r["question"], "answer": r[f"m{MAIN_M}"]["answer"],
                               "reference": r["reference"], "string": r[f"m{MAIN_M}"]["correct"],
                               "judge": r["judge_local"]}
                              for r in records if bool(r["judge_local"]) != r[f"m{MAIN_M}"]["correct"]],
        }
        if all("judge_api" in r for r in records):
            summary["judge"]["api_accuracy_judge"] = float(np.mean([bool(r["judge_api"]) for r in records]))

    # Demo examples: a confident correct answer and the most uncertain question.
    order = sorted(range(n), key=lambda i: evse_scores[i])
    confident = next((i for i in order if local_correct[i]), order[0])
    uncertain = order[-1]
    summary["demo_examples"] = {
        "confident": {"question": records[confident]["question"], "evse": evse_scores[confident],
                      "answer": records[confident][f"m{MAIN_M}"]["answer"]},
        "escalated": {"question": records[uncertain]["question"], "evse": evse_scores[uncertain],
                      "answer": records[uncertain][f"m{MAIN_M}"]["answer"],
                      "api_answer": records[uncertain].get("api", {}).get("text"),
                      "reference": records[uncertain]["reference"]},
    }

    (out_dir / "per_question.json").write_text(json.dumps(records, indent=1, ensure_ascii=False), encoding="utf-8")
    write_csv(records, out_dir / "per_question.csv")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    try:
        make_figures(records, summary, out_dir)
    except ImportError:  # pragma: no cover - matplotlib missing
        log.warning("matplotlib not installed: no figures")
    (out_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    return summary


def write_csv(records: list[dict], path: Path) -> None:
    import csv

    fields = ["id", "question", "reference", "answer_m5", "correct_m5", "evse_m5", "se_m5",
              "unobserved_mass_m5", "n_clusters_m5", "evse_m3", "se_m3", "evse_m10", "se_m10",
              "api_answer", "api_correct", "api_cost_usd", "judge_local", "judge_api"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({
                "id": r["id"], "question": r["question"], "reference": r["reference"],
                "answer_m5": r["m5"]["answer"], "correct_m5": r["m5"]["correct"],
                "evse_m5": round(r["m5"]["evse"], 4), "se_m5": round(r["m5"]["se"], 4),
                "unobserved_mass_m5": round(r["m5"]["unobserved_mass"], 4),
                "n_clusters_m5": r["m5"]["n_clusters"],
                "evse_m3": round(r["m3"]["evse"], 4), "se_m3": round(r["m3"]["se"], 4),
                "evse_m10": round(r["m10"]["evse"], 4), "se_m10": round(r["m10"]["se"], 4),
                "api_answer": r.get("api", {}).get("text"), "api_correct": r.get("api", {}).get("correct"),
                "api_cost_usd": r.get("api", {}).get("cost_usd"),
                "judge_local": r.get("judge_local"), "judge_api": r.get("judge_api"),
            })


def make_figures(records: list[dict], summary: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wrong = _wrong(records, MAIN_M)
    colors = {"evse": "#1f6feb", "se": "#d1495b", "random": "#8b8b8b"}

    # ROC curves of EVSE and SE (M = 5).
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name in ("evse", "se"):
        fpr, tpr, _ = metrics.roc_curve(_scores(records, MAIN_M, name), wrong)
        auc = summary["by_m"][str(MAIN_M)][f"auroc_{name}"]
        ax.plot(fpr, tpr, color=colors[name], lw=2, label=f"{name.upper()} (AUROC {auc:.2f})")
    ax.plot([0, 1], [0, 1], ls="--", color=colors["random"], lw=1, label="chance")
    ax.set_xlabel("False positive rate (correct answers flagged)")
    ax.set_ylabel("True positive rate (wrong answers flagged)")
    ax.set_title("Detecting wrong local answers (M = 5)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "roc.png", dpi=200)
    plt.close(fig)

    # Score distributions for correct vs wrong answers.
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, name in zip(axes, ("evse", "se")):
        scores = _scores(records, MAIN_M, name)
        ax.hist([s for s, w in zip(scores, wrong) if not w], bins=12, alpha=0.7, color="#2da44e", label="correct")
        ax.hist([s for s, w in zip(scores, wrong) if w], bins=12, alpha=0.7, color="#cf222e", label="wrong")
        if name == "evse":
            ax.axvline(summary["threshold"]["evse"], color="black", ls="--", lw=1, label="threshold")
        ax.set_xlabel(f"{name.upper()} (bits)")
        ax.legend(frameon=False)
    axes[0].set_ylabel("questions")
    fig.tight_layout()
    fig.savefig(out_dir / "score_distributions.png", dpi=200)
    plt.close(fig)

    # Influence of M.
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for name in ("evse", "se"):
        ys = [summary["by_m"][str(m)][f"auroc_{name}"] for m in M_VALUES]
        ax.plot(M_VALUES, ys, marker="o", color=colors[name], lw=2, label=name.upper())
    ax.set_xticks(M_VALUES)
    ax.set_xlabel("number of samples M")
    ax.set_ylabel("AUROC")
    ax.set_title("Influence of M")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "m_study.png", dpi=200)
    plt.close(fig)

    # Extension: accuracy vs share of questions sent to the API.
    if "tradeoff" in summary:
        fig, ax = plt.subplots(figsize=(5.2, 4))
        for name in ("evse", "se"):
            curve = summary["tradeoff"][name]
            ax.plot([c["api_call_rate"] * 100 for c in curve], [c["accuracy"] * 100 for c in curve],
                    color=colors[name], lw=2, drawstyle="steps-post", label=f"gate on {name.upper()}")
        local_acc = summary["by_m"][str(MAIN_M)]["local_accuracy"] * 100
        api_acc = summary["api_accuracy"] * 100
        ax.plot([0, 100], [local_acc, api_acc], ls="--", color=colors["random"], label="random gate")
        point = summary["at_threshold"]
        ax.scatter([point["api_call_rate"] * 100], [point["accuracy"] * 100], color="black", zorder=5,
                   label=f"chosen threshold ({summary['threshold']['evse']:.2f} bits)")
        ax.set_xlabel("questions escalated to the API (%)")
        ax.set_ylabel("hybrid accuracy (%)")
        ax.set_title("Accuracy / cost trade-off")
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / "tradeoff.png", dpi=200)
        plt.close(fig)


def _fmt_ci(ci) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def summary_markdown(s: dict) -> str:
    main = s["by_m"][str(MAIN_M)]
    lines = [
        "# Evaluation summary",
        "",
        f"Local model: `{s['local_model']}`. API model: `{s['api_model']}`. Questions: {s['n_questions']} "
        "(TriviaQA rc.nocontext validation, fixed random subset).",
        "",
        "## Detecting wrong answers (M = 5)",
        "",
        "| Score | AUROC | 95% bootstrap CI |",
        "| --- | --- | --- |",
        f"| EVSE | {main['auroc_evse']:.3f} | {_fmt_ci(main['auroc_evse_ci95'])} |",
        f"| SE | {main['auroc_se']:.3f} | {_fmt_ci(main['auroc_se_ci95'])} |",
        "",
        f"Local accuracy (string match): {main['local_accuracy']:.0%}. "
        f"Mean EVSE: {s['mean_evse_correct']:.2f} bits on correct answers, {s['mean_evse_wrong']:.2f} on wrong ones. "
        f"Mean unobserved mass m(Theta): {s['mean_unobserved_mass']:.2f}.",
        "",
        "## Escalation threshold",
        "",
        f"Chosen threshold: **EVSE > {s['threshold']['evse']:.3f} bits** "
        f"({s['threshold']['rule']}; J = {s['threshold']['youden_j_evse']:.2f}).",
    ]
    if "at_threshold" in s:
        t = s["at_threshold"]
        lines += [
            "",
            "## Accuracy / cost trade-off",
            "",
            "| System | Accuracy | API calls | API cost (USD) |",
            "| --- | --- | --- | --- |",
            f"| Local only | {main['local_accuracy']:.0%} | 0 | 0 |",
            f"| Hybrid, EVSE gate (chosen threshold) | {t['accuracy']:.0%} | {t['api_calls']} | {t['cost_usd']:.4f} |",
            f"| Hybrid, SE gate (its own Youden threshold) | {s['at_threshold_se']['accuracy']:.0%} | "
            f"{s['at_threshold_se']['api_calls']} | {s['at_threshold_se']['cost_usd']:.4f} |",
            f"| Random gate, same number of calls | {s['random_gate_accuracy_same_rate']:.0%} | {t['api_calls']} | |",
            f"| API only | {s['api_accuracy']:.0%} | {s['n_questions']} | {s['api_cost_all_usd']:.4f} |",
            "",
            f"With the chosen threshold the API fixes {t['fixed_by_api']} wrong local answers and breaks "
            f"{t['broken_by_api']} correct ones, and {t['api_calls_saved']} of {s['n_questions']} API calls are saved. "
            f"Leave-one-out estimate of the hybrid accuracy: {s['loo_hybrid_accuracy']:.0%}. "
            f"Area under the accuracy-vs-calls curve: EVSE {s['tradeoff_area_evse']:.3f}, SE {s['tradeoff_area_se']:.3f}.",
        ]
    lines += ["", "## Influence of the number of samples M", "", "| M | AUROC EVSE | AUROC SE | Local accuracy |",
              "| --- | --- | --- | --- |"]
    for m in M_VALUES:
        r = s["by_m"][str(m)]
        lines.append(f"| {m} | {r['auroc_evse']:.3f} | {r['auroc_se']:.3f} | {r['local_accuracy']:.0%} |")
    if "judge" in s:
        j = s["judge"]
        lines += ["", "## Claude as a judge vs string matching", "",
                  f"Local accuracy: {j['local_accuracy_string']:.0%} by string matching, "
                  f"{j['local_accuracy_judge']:.0%} by the judge. Agreement {j['agreement']:.0%}, "
                  f"Cohen's kappa {j['cohen_kappa']:.2f}. AUROC with judge labels: EVSE "
                  f"{j['auroc_evse_judge_labels']:.3f}, SE {j['auroc_se_judge_labels']:.3f}."]
        if j["disagreements"]:
            lines += ["", "| Question | Local answer | Reference | String match | Judge |", "| --- | --- | --- | --- | --- |"]
            for d in j["disagreements"]:
                lines.append(f"| {d['question']} | {d['answer']} | {d['reference']} | {d['string']} | {d['judge']} |")
    lat = s["latency_s"]
    lines += ["", "## Latency", "", f"Local sampling (10 answers): {lat['local_sampling_mean']:.2f} s per question. "
              f"NLI + scoring: {lat['local_scoring_mean']:.2f} s." +
              (f" Claude API: {lat['api_mean']:.2f} s per call." if "api_mean" in lat else "")]
    d = s["demo_examples"]
    lines += ["", "## Demo examples", "",
              f"* Confident: \"{d['confident']['question']}\" -> {d['confident']['answer']} (EVSE {d['confident']['evse']:.2f})",
              f"* Escalated: \"{d['escalated']['question']}\" -> local {d['escalated']['answer']}, "
              f"API {d['escalated']['api_answer']}, reference {d['escalated']['reference']} (EVSE {d['escalated']['evse']:.2f})",
              ""]
    return "\n".join(lines)
