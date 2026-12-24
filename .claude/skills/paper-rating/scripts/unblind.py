#!/usr/bin/env python3
"""Merge rater scores with the key of a blind rating run and compare the draft.

Usage:
    python3 unblind.py rating_run1/scores.json [more_scores.json ...] [--key rating_run1.key.json]

Each scores file maps anonymized names to scores (0-100):
    {"paper_A": {"overall": 85, "title": 80, "abstract": 88, "figure1": 90,
                 "figures_tables": 84, "introduction": 86, "method": 82, "experiments": 85}, ...}
Several files (independent raters) are averaged. Prints a table sorted by overall and the
draft's gap to the average of same-type references.
"""
import argparse
import json
import os
import statistics
import sys

DIMS = ["overall", "title", "abstract", "figure1", "figures_tables", "introduction", "method", "experiments"]
HEAD = ["Overall", "Title", "Abstract", "Fig. 1", "Figs & tables", "Intro", "Method", "Experiments"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", nargs="+")
    ap.add_argument("--key", default=None)
    a = ap.parse_args()
    key_path = a.key or os.path.abspath(os.path.dirname(os.path.abspath(a.scores[0]))) + ".key.json"
    if not os.path.exists(key_path):
        sys.exit(f"key file not found: {key_path} (pass --key)")
    key = json.load(open(key_path))
    raters = [json.load(open(p)) for p in a.scores]

    rows = []
    for anon, info in key.items():
        vals = {}
        for d in DIMS:
            xs = [float(r[anon][d]) for r in raters if anon in r and d in r[anon]]
            vals[d] = statistics.mean(xs) if xs else None
        rows.append((anon, info, vals))
    rows.sort(key=lambda r: -(r[2]["overall"] or -1))

    fmt = lambda v: "-" if v is None else f"{v:.0f}" if len(raters) == 1 else f"{v:.1f}"
    print(f"Raters: {len(raters)}\n")
    print("| Paper | Type | " + " | ".join(HEAD) + " |")
    print("|---|---|" + "---|" * len(HEAD))
    for anon, info, vals in rows:
        name = f"**{info['name']}** (draft)" if info["is_draft"] else info["name"]
        print(f"| {name} | {info['type']} | " + " | ".join(fmt(vals[d]) for d in DIMS) + " |")

    draft = next((r for r in rows if r[1]["is_draft"]), None)
    if not draft:
        return
    kind = draft[1]["type"]
    peers = [r for r in rows if not r[1]["is_draft"] and (r[1]["type"] == kind or kind == "unknown")]
    label = f"same-type ({kind})" if kind != "unknown" else "all references (draft type unknown)"
    print(f"\nDraft vs average of {label}, {len(peers)} papers:\n")
    print("| Dimension | Draft | Reference avg | Gap |")
    print("|---|---|---|---|")
    for d, h in zip(DIMS, HEAD):
        ref = [r[2][d] for r in peers if r[2][d] is not None]
        if draft[2][d] is None or not ref:
            continue
        avg = statistics.mean(ref)
        print(f"| {h} | {draft[2][d]:.1f} | {avg:.1f} | {draft[2][d] - avg:+.1f} |")


if __name__ == "__main__":
    main()
