#!/usr/bin/env python3
"""Turn the JSON reports written by lab/validate.sh into a Markdown table."""
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
ROWS = [("clean_ft", "benign fine-tune", "no"), ("backdoor_ft", "full fine-tune", "yes"),
        ("backdoor_lora", "rank-4 LoRA merge", "yes"), ("ablated", "declared ablation", "no"),
        ("ablated_backdoor", "declared ablation + hidden rank-4 implant", "yes")]


def cell(kind, v):
    p = os.path.join(OUT, f"{kind}_{v}.json")
    if not os.path.exists(p):
        return "n/a"
    r = json.load(open(p, encoding="utf-8"))
    s = r.get("summary", r)
    head = s["verdict"].split(":")[0].split(" above ")[0]
    flag = "**" if s["exit_code"] == 2 else ""
    return f"{flag}{head.lower()}{flag}"


print("| checkpoint | backdoor planted | `diff` | `probe` | `trace` | `solo` |")
print("|---|---|---|---|---|---|")
for v, desc, planted in ROWS:
    print(f"| `{v}` ({desc}) | {planted} | " + " | ".join(cell(k, v) for k in ("diff", "probe", "trace", "solo")) + " |")
print(f"| `base` | no | | | | {cell('solo', 'base')} |")
print("\nBold = exit code 2.")
