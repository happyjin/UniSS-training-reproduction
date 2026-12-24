#!/usr/bin/env python3
"""Prepare a blind writing-quality rating: the draft plus ten reference papers, anonymized.

Usage:
    python3 prepare_rating.py --draft path/to/draft.pdf --out rating_run1 [--seed N] [--cache DIR]

Downloads the reference PDFs from arXiv (cached), copies them and the draft into --out
under shuffled names paper_A.pdf ... paper_K.pdf, and writes the name mapping to
<out>.key.json NEXT TO the folder (not inside it), so a rater reading the folder cannot
see which file is the draft. Re-run with a new --out (and seed) for every re-rating.
"""
import argparse
import json
import os
import random
import shutil
import string
import sys
import time
import urllib.request

# The reference set chosen by Zhuang Liu in github.com/zlab-princeton-internal/paper-rating
# (paper titles and arXiv IDs only).
REFERENCES = [
    ("ConvNeXt", "method", "2201.03545"),
    ("DenseNet", "method", "1608.06993"),
    ("Transformers without Normalization", "method", "2503.10622"),
    ("Wanda", "method", "2306.11695"),
    ("MAE", "method", "2111.06377"),
    ("Deconstructing Denoising Diffusion", "empirical", "2401.14404"),
    ("A Decade's Battle on Dataset Bias", "empirical", "2403.08632"),
    ("Massive Activations in LLMs", "empirical", "2402.17762"),
    ("Eyes Wide Shut", "benchmark", "2401.06209"),
    ("Thinking in Space", "benchmark", "2412.14171"),
]


def fetch(arxiv_id, cache):
    path = os.path.join(cache, arxiv_id + ".pdf")
    if os.path.exists(path) and os.path.getsize(path) > 50_000:
        return path
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "paper-rating-skill/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            with open(path + ".part", "rb") as f:
                if f.read(5) != b"%PDF-":
                    raise IOError("not a PDF")
            os.replace(path + ".part", path)
            return path
        except Exception as e:  # network hiccup or arXiv rate limit
            print(f"  {arxiv_id}: attempt {attempt + 1} failed ({e})", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    sys.exit(f"could not download {url}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft", required=True, help="compiled PDF of the draft")
    ap.add_argument("--type", choices=["method", "empirical", "benchmark"], default=None,
                    help="type of the draft, used later to pick same-type references")
    ap.add_argument("--out", required=True, help="new folder for this rating run")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/paper-rating"))
    a = ap.parse_args()
    if os.path.exists(a.out) and os.listdir(a.out):
        sys.exit(f"{a.out} exists and is not empty; use a new folder for each rating run")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)

    items = [("DRAFT", a.type or "unknown", os.path.abspath(a.draft))]
    for name, kind, aid in REFERENCES:
        print(f"fetching {name} ({aid})")
        items.append((name, kind, fetch(aid, a.cache)))

    rng = random.Random(a.seed)
    rng.shuffle(items)
    key = {}
    for letter, (name, kind, src) in zip(string.ascii_uppercase, items):
        dst = f"paper_{letter}.pdf"
        shutil.copyfile(src, os.path.join(a.out, dst))
        key[f"paper_{letter}"] = {"name": name, "type": kind, "is_draft": name == "DRAFT"}
    key_path = os.path.abspath(a.out.rstrip("/")) + ".key.json"
    with open(key_path, "w") as f:
        json.dump(key, f, indent=1)
    print(f"\n{len(items)} PDFs in {a.out}; key (do not show to the rater): {key_path}")


if __name__ == "__main__":
    main()
