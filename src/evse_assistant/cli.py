"""Command-line interface (also a fallback for the demo if the web UI misbehaves).

    uv run evse-ask "Who wrote the opera Carmen?"
    uv run evse-ask --threshold 0.8 --no-api "In which year did the Titanic sink?"
"""

from __future__ import annotations

import argparse
import json

from .assistant import build_assistant
from .config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid local/API assistant gated by EVSE")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--samples", type=int, default=None, help="M, number of sampled answers")
    parser.add_argument("--no-api", action="store_true")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()

    settings = Settings.from_env()
    assistant = build_assistant(settings, with_api=not args.no_api)
    r = assistant.ask(" ".join(args.question), threshold=args.threshold, num_samples=args.samples)
    if args.json:
        print(json.dumps(r.to_dict(), indent=1, ensure_ascii=False))
        return

    res = r.local
    print(f"\nQuestion: {r.question}")
    print(f"Answer:   {r.final_answer}   [answered by: {r.answered_by}]")
    print(f"EVSE = {res.evse:.3f} bits | SE = {res.se:.3f} bits | m(Theta) = {res.unobserved_mass:.3f} "
          f"| threshold = {r.threshold:.3f} ({'ESCALATED' if r.escalated else 'kept local'})")
    if r.api_error:
        print(f"API: {r.api_error}")
    print("\nSampled answers:")
    for s in res.samples:
        print(f"  p = {s.prob:.4f}   {s.text}")
    print("\nClusters:")
    for row in res.clusters_table():
        tag = " (vague)" if row["vague"] else ""
        print(f"  p = {row['probability']:.4f}   {' / '.join(row['answers'])}{tag}")
    print("\nTimings: " + ", ".join(f"{k} {v:.2f}s" for k, v in r.timings.items()))
    if r.api:
        print(f"API: {r.api.model}, {r.api.input_tokens} in / {r.api.output_tokens} out tokens, ${r.api.cost_usd:.5f}")


if __name__ == "__main__":
    main()
