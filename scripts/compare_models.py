"""Compare two evaluation runs (extension: two local lite LLMs).

    uv run python scripts/compare_models.py main phi35
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
tags = sys.argv[1:] or ["main"]
rows = []
for tag in tags:
    s = json.loads((ROOT / tag / "summary.json").read_text())
    m5 = s["by_m"]["5"]
    rows.append((s["local_model"], m5["local_accuracy"], m5["auroc_evse"], m5["auroc_se"],
                 s.get("at_threshold", {}).get("accuracy"), s.get("at_threshold", {}).get("api_calls")))
lines = ["| Local model | Local accuracy | AUROC EVSE | AUROC SE | Hybrid accuracy | API calls |",
         "| --- | --- | --- | --- | --- | --- |"]
for name, acc, ae, ase, hyb, calls in rows:
    hyb_s = f"{hyb:.0%}" if hyb is not None else "n/a"
    lines.append(f"| {name} | {acc:.0%} | {ae:.3f} | {ase:.3f} | {hyb_s} | {calls if calls is not None else 'n/a'} |")
text = "\n".join(lines)
(ROOT / "model_comparison.md").write_text("# Local model comparison\n\n" + text + "\n")
print(text)
