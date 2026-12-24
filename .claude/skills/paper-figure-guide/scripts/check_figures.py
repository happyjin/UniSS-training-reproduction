#!/usr/bin/env python3
"""Check the figures and tables of a LaTeX paper against the Zhuang Liu Lab figure guide.

Usage:
    python3 check_figures.py path/to/main.tex [--json]

Checks (standard library only):
  * every \\includegraphics file: raster vs vector, fonts embedded in PDF figures
    (serif fonts such as Times/CMR/Nimbus Roman, Type 3 fonts from matplotlib defaults);
  * tables: vertical rules in tabular specs, whole bold rows/headers, caption placement;
  * captions: very short captions, caption font size setup;
  * every figure/table label is referenced in the text;
  * rhythm: long runs of tables without a figure, and vice versa.
"""
import argparse
import json
import os
import re
import zlib
from collections import defaultdict

findings = []


def add(rule, sev, where, msg):
    f, n = where if where else ("", 0)
    findings.append({"rule": rule, "severity": sev, "file": f, "line": n, "message": msg})


def strip_comment(line):
    out, i = [], 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            out.append(line[i:i + 2]); i += 2; continue
        if line[i] == "%":
            break
        out.append(line[i]); i += 1
    return "".join(out)


def load_tex(path, seen=None, root=None):
    seen = seen if seen is not None else set()
    path = os.path.abspath(path)
    root = root or os.path.dirname(path)  # LaTeX resolves \\input against the main file's folder
    if path in seen or not os.path.exists(path):
        return []
    seen.add(path)
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, raw in enumerate(f, 1):
            code = strip_comment(raw.rstrip("\n"))
            rows.append((path, n, code))
            for m in re.finditer(r"\\(?:input|include|subfile)\{([^}]+)\}", code):
                for d in (root, os.path.dirname(path)):
                    cand = os.path.join(d, m.group(1).strip())
                    cand = cand if cand.endswith(".tex") else cand + ".tex"
                    if os.path.exists(cand):
                        rows.extend(load_tex(cand, seen, root))
                        break
    return rows


# ------------------------------------------------------------------ PDF fonts

SERIF = re.compile(r"times|cmr\d|cmbx|cmti|lmroman|nimbusrom|georgia|dejavuserif|garamond|palatino|"
                   r"minion|libertine|cambria|serif(?!.*sans)|stix|termes|bookman|charter|utopia", re.I)


def pdf_fonts(path):
    """Font names and subtypes in a PDF, scanning raw and Flate-decoded streams."""
    data = open(path, "rb").read()
    chunks = [data]
    for m in re.finditer(rb"stream\r?\n", data):
        end = data.find(b"endstream", m.end())
        if end < 0:
            continue
        try:
            chunks.append(zlib.decompress(data[m.end():end]))
        except zlib.error:
            pass
    fonts, type3 = set(), False
    for c in chunks:
        for m in re.finditer(rb"/BaseFont\s*/([^\s/\[\]<>()]+)", c):
            fonts.add(re.sub(r"^[A-Z]{6}\+", "", m.group(1).decode("latin-1")))
        if re.search(rb"/Subtype\s*/Type3", c):
            type3 = True
    return fonts, type3


def resolve(name, base, gpaths):
    exts = ["", ".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg"]
    for d in [base] + gpaths:
        for e in exts:
            p = os.path.normpath(os.path.join(d, name + e))
            if os.path.isfile(p):
                return p
    return None


# ------------------------------------------------------------------ checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tex")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rows = load_tex(a.tex)
    base = os.path.dirname(os.path.abspath(a.tex))
    text_all = "\n".join(r[2] for r in rows)
    gpaths = [os.path.join(base, g) for g in re.findall(r"\{([^{}]+)\}", " ".join(
        re.findall(r"\\graphicspath\{((?:\{[^}]*\})+)\}", text_all)))]

    if not re.search(r"\\captionsetup\{[^}]*font=(footnotesize|small|scriptsize)", text_all) and \
       not re.search(r"\\usepackage\[[^\]]*font=(footnotesize|small|scriptsize)[^\]]*\]\{caption\}", text_all):
        add("Captions", "hint", None, "no caption font size set; consider \\captionsetup{font=footnotesize} (or small) if the venue allows")

    # --- graphics
    seen_files = set()
    for f, n, code in rows:
        for m in re.finditer(r"\\includegraphics\*?(?:\[[^\]]*\])?\{([^}]+)\}", code):
            name = m.group(1).strip()
            p = resolve(name, os.path.dirname(f), gpaths) or resolve(name, base, gpaths)
            if not p:
                add("Tools", "warn", (f, n), f"figure file not found: {name}")
                continue
            if p in seen_files:
                continue
            seen_files.add(p)
            ext = os.path.splitext(p)[1].lower()
            rel = os.path.relpath(p, base)
            if ext in (".png", ".jpg", ".jpeg"):
                add("Tools/Export", "hint", (f, n), f"{rel} is raster; fine for photos/samples, but plots and diagrams should be vector PDF")
            elif ext == ".pdf":
                try:
                    fonts, type3 = pdf_fonts(p)
                except OSError as e:
                    add("Tools", "warn", (f, n), f"cannot read {rel}: {e}")
                    continue
                serif = sorted(x for x in fonts if SERIF.search(x))
                if serif:
                    add("Font", "warn", (f, n), f"{rel} uses serif font(s) {serif}; use Arial/Helvetica in figures")
                if type3:
                    add("Font", "hint", (f, n), f"{rel} has Type 3 fonts (matplotlib default); set rcParams['pdf.fonttype']=42")
                if not fonts and not type3:
                    add("Font", "hint", (f, n), f"{rel}: no embedded fonts found (text converted to outlines, or no text); check text size at 100% zoom")

    # --- TikZ text inherits the document font (serif in most templates)
    for f, n, code in rows:
        if "\\begin{tikzpicture}" in code and not re.search(r"sffamily|sf\b|Arial|Helvetica", code):
            add("Font", "hint", (f, n), "TikZ picture without font=\\sffamily; its text renders in the serif body font")

    # --- floats: captions, labels, tables
    labels, floats = {}, []
    env, start, buf = None, None, []
    for f, n, code in rows:
        m = re.search(r"\\begin\{(figure\*?|table\*?|wrapfigure|wraptable)\}", code)
        if m and env is None:
            env, start, buf = m.group(1).rstrip("*"), (f, n), []
        if env:
            buf.append((f, n, code))
        if env and re.search(r"\\end\{(figure\*?|table\*?|wrapfigure|wraptable)\}", code):
            floats.append((env, start, buf))
            env = None
    for kind, start, buf in floats:
        body = "\n".join(c for _, _, c in buf)
        is_table = "table" in kind
        cap = re.search(r"\\caption(?:\[[^\]]*\])?\{", body)
        if not cap:
            add("Captions", "warn", start, f"{kind} without \\caption")
        else:
            i, d = cap.end(), 1
            while i < len(body) and d:
                d += {"{": 1, "}": -1}.get(body[i], 0); i += 1
            ctext = re.sub(r"\\\w+\*?(\{[^}]*\})?", " ", body[cap.end():i - 1])
            words = len(re.findall(r"[A-Za-z]\w*", ctext))
            if words < 8:
                add("Captions", "hint", start, f"{kind} caption has ~{words} words; key figures/tables need detailed captions")
            if is_table and "\\begin{tabular" in body and cap.start() < body.find("\\begin{tabular"):
                add("Captions", "hint", start, "table caption is above the table; the guide prefers below unless the venue requires above")
        for lm in re.finditer(r"\\label\{([^}]+)\}", body):
            labels[lm.group(1)] = (kind, start)
        if is_table:
            for tm in re.finditer(r"\\begin\{tabular\*?\}(?:\{[^}]*\})?\{((?:[^{}]|\{[^{}]*\})*)\}", body):
                if "|" in tm.group(1):
                    add("Tables", "warn", start, f"vertical rules in tabular spec '{tm.group(1)}'; remove all vertical lines")
            tab = body[body.find("\\begin{tabular"):] if "\\begin{tabular" in body else body
            rows_ = [r for r in tab.split("\\\\") if "&" in r]
            for ri, line in enumerate(rows_):
                cells = line.split("&")
                first = re.sub(r"\\(?:shline|hline|toprule|midrule|bottomrule|cline\{[^}]*\})", "", cells[0]).strip()
                bold = sum(1 for c in cells if "\\textbf" in c or "\\bf " in c)
                if (ri == 0 and bold >= 2) or (first.startswith(("\\textbf", "\\bf ")) and bold >= 0.7 * len(cells)):
                    what = "header row" if ri == 0 else "whole row"
                    add("Tables", "hint", start, f"bold {what}; bold only the best result in each column")
                    break
            if body.count("\\hline") > 6:
                add("Tables", "hint", start, f"{body.count(chr(92) + 'hline')} \\hline rules; use few rules (top, below header, bottom) and enough row spacing")

    refs = set()
    for _, _, code in rows:
        for m in re.finditer(r"\\(?:ref|cref|Cref|autoref)\{([^}]+)\}", code):
            refs.update(k.strip() for k in m.group(1).split(","))
    for lab, (kind, where) in labels.items():
        if lab not in refs:
            add("Layout", "warn", where, f"{kind} '{lab}' is never referenced in the text")
    for kind, start, buf in floats:
        if not re.search(r"\\label\{", "\n".join(c for _, _, c in buf)):
            add("Layout", "hint", start, f"{kind} has no \\label, so it cannot be referenced")

    # --- rhythm
    seq = ["T" if "table" in k else "F" for k, _, _ in floats]
    run, prev = 0, None
    for i, s in enumerate(seq):
        run = run + 1 if s == prev else 1
        prev = s
        if run == 4:
            add("Variety & Rhythm", "hint", floats[i][1],
                f"4+ {'tables' if s == 'T' else 'figures'} in a row; interleave figures and tables")
    add("Summary", "info", None, f"{seq.count('F')} figures, {seq.count('T')} tables, {len(seen_files)} graphics files")

    order = {"error": 0, "warn": 1, "hint": 2, "info": 3}
    findings.sort(key=lambda x: (order[x["severity"]], x["rule"], x["file"], x["line"]))
    if a.json:
        print(json.dumps(findings, indent=1, ensure_ascii=False)); return
    print(f"# check_figures: {a.tex}\n")
    for x in findings:
        loc = f"{os.path.relpath(x['file'], base)}:{x['line']}" if x["file"] else "-"
        print(f"[{x['severity']:5}] {x['rule']:16} {loc:30} {x['message']}")


if __name__ == "__main__":
    main()
