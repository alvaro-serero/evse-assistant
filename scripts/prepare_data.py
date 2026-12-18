"""Select the 50 TriviaQA questions used by the evaluation and save them to data/.

    uv run python scripts/prepare_data.py            # 50 questions, seed 42

The file is committed, so the whole team evaluates on exactly the same questions.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evse_assistant.config import DATA_DIR  # noqa: E402
from evse_assistant.evaluation import prepare_triviaqa  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=50)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", type=Path, default=DATA_DIR / "triviaqa_50.json")
args = parser.parse_args()

rows = prepare_triviaqa(args.out, n=args.n, seed=args.seed)
print(f"saved {len(rows)} questions to {args.out}")
for r in rows[:3]:
    print(" -", r["question"], "->", r["answer"])
