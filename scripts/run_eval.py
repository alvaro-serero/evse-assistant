"""Run the mini-evaluation: sample, score, escalate, judge, analyse.

    uv run python scripts/run_eval.py                       # main run (Qwen2.5-3B, Claude, judge)
    uv run python scripts/run_eval.py --limit 5             # quick smoke test on 5 questions
    uv run python scripts/run_eval.py --no-api --no-judge   # local only, no API cost
    uv run python scripts/run_eval.py --model microsoft/Phi-3.5-mini-instruct --tag phi35

Everything is cached in cache/, so a re-run only computes what is missing.
Results go to results/<tag>/ (summary.md, summary.json, per_question.csv, figures).
The main run also writes results/threshold.json, which the app uses by default.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evse_assistant.config import CACHE_DIR, DATA_DIR, RESULTS_DIR, THRESHOLD_FILE, Settings  # noqa: E402
from evse_assistant.evaluation import analyze, collect, load_questions  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--questions", type=Path, default=DATA_DIR / "triviaqa_50.json")
parser.add_argument("--model", default=None, help="Hugging Face id of the local LLM (default: LOCAL_MODEL)")
parser.add_argument("--tag", default="main", help="results/<tag>/ output folder")
parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
parser.add_argument("--no-api", action="store_true", help="skip Claude's answers (no trade-off)")
parser.add_argument("--no-judge", action="store_true", help="skip the LLM-as-judge extension")
parser.add_argument("--no-threshold", action="store_true", help="do not write results/threshold.json")
args = parser.parse_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
settings = Settings.from_env()
model_name = args.model or settings.local_model
questions = load_questions(args.questions)[: args.limit]

from evse_assistant.local_llm import LocalLLM  # noqa: E402
from evse_assistant.nli import DebertaNLI  # noqa: E402

llm = LocalLLM(model_name, device=settings.local_device, dtype=settings.local_dtype)
print(f"local model: {model_name}, {llm.num_parameters / 1e9:.2f}B parameters, device {llm.device}")
nli = DebertaNLI(settings.nli_model, device=settings.local_device)
api = judge = None
if not args.no_api:
    from evse_assistant.api_llm import ClaudeLLM

    api = ClaudeLLM(settings.api_model, effort=settings.api_effort)
if not args.no_judge:
    from evse_assistant.api_llm import ClaudeJudge

    judge = ClaudeJudge(settings.judge_model)

records = collect(questions, llm, nli, CACHE_DIR, api=api, judge=judge,
                  max_new_tokens=settings.max_new_tokens, model_tag=model_name.replace("/", "__"))
out_dir = RESULTS_DIR / args.tag
summary = analyze(records, out_dir, model_name=f"{model_name} ({llm.num_parameters / 1e9:.2f}B)",
                  api_model=settings.api_model if api else "")
summary["local_model_parameters"] = llm.num_parameters
(out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

if args.tag == "main" and not args.no_threshold and args.limit is None:
    THRESHOLD_FILE.write_text(json.dumps({
        "threshold": summary["threshold"]["evse"],
        "rule": summary["threshold"]["rule"],
        "local_model": model_name,
        "n_questions": len(records),
    }, indent=1))
    print(f"threshold saved to {THRESHOLD_FILE}")

print((out_dir / "summary.md").read_text())
