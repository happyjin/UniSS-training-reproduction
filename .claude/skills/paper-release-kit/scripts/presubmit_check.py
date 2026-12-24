#!/usr/bin/env python3
"""Pre-submission / arXiv-upload checks for a LaTeX paper project.

Usage:
    python3 presubmit_check.py path/to/main.tex [--abstract]

Reports (writing guide SUB.*, P.*, AP.*):
  * author comments still visible (\\commentstrue, TODO/FIXME, \\todo, colored comment macros);
  * number of LaTeX % comment lines (public once on arXiv);
  * files in the project that main.tex never uses (old versions, unused figures/.bib/.tex);
  * appendix starting command and table of contents for long appendices;
  * with --abstract: the abstract as plain text for OpenReview/arXiv (LaTeX removed).
"""
import argparse
import os
import re
import sys


def strip_comment(line):
    out, i = [], 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            out.append(line[i:i + 2]); i += 2; continue
        if line[i] == "%":
            break
        out.append(line[i]); i += 1
    return "".join(out)


def load(path, root, seen, used):
    path = os.path.abspath(path)
    if path in seen or not os.path.exists(path):
        return []
    seen.add(path)
    used.add(path)
    rows = []
    for n, raw in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
        raw = raw.rstrip("\n")
        code = strip_comment(raw)
        rows.append((path, n, raw, code))
        for m in re.finditer(r"\\(?:input|include|subfile)\{([^}]+)\}", code):
            for d in (root, os.path.dirname(path)):
                c = os.path.join(d, m.group(1).strip())
                c = c if c.endswith(".tex") else c + ".tex"
                if os.path.exists(c):
                    rows.extend(load(c, root, seen, used)); break
    return rows


def plain_abstract(rows):
    macros = {}
    for _, _, _, code in rows:
        for m in re.finditer(r"\\(?:newcommand|renewcommand|def)\*?\s*\{?\\(\w+)\}?\s*\{((?:[^{}]|\{[^{}]*\})*)\}", code):
            body = re.sub(r"\\xspace\b|\\textsc|\\textbf|\\emph|\\textit|[{}]", "", m.group(2)).strip()
            if "#" not in body and body:
                macros[m.group(1)] = body
    text, inside = [], False
    for _, _, _, code in rows:
        if "\\begin{abstract}" in code:
            inside = True; code = code.split("\\begin{abstract}", 1)[1]
        if inside:
            if "\\end{abstract}" in code:
                text.append(code.split("\\end{abstract}", 1)[0]); break
            text.append(code)
    if not text:
        return None, []
    s = " ".join(text)
    s = re.sub(r"\\footnote\{(?:[^{}]|\{[^{}]*\})*\}", "", s)
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = re.sub(r"~?\\cite[tp]?\*?(?:\[[^\]]*\])*\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:emph|textbf|textit|textsc|texttt|mbox|text)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\href\{([^}]*)\}\{([^}]*)\}", r"\2 (\1)", s)
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
    for k, v in sorted(macros.items(), key=lambda kv: -len(kv[0])):
        s = re.sub(r"\\" + k + r"\b(\{\})?", lambda _m, v=v: v, s)
    s = s.replace("\\%", "%").replace("~", " ").replace("``", '"').replace("''", '"').replace("\\&", "&")
    s = re.sub(r"\\[,;: ]", " ", s)
    warn = []
    if "$" in s:
        warn.append("math ($...$) left in the abstract; check it renders on OpenReview/arXiv")
    left = sorted(set(re.findall(r"\\[a-zA-Z]+", s)))
    if left:
        warn.append(f"unexpanded LaTeX commands: {left}")
    return re.sub(r"\s+", " ", s).strip(), warn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tex")
    ap.add_argument("--abstract", action="store_true")
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(a.tex))
    used = set()
    rows = load(a.tex, root, set(), used)
    if not rows:
        sys.exit(f"cannot read {a.tex}")
    allcode = "\n".join(r[3] for r in rows)
    out = []

    if re.search(r"\\commentstrue", allcode):
        out.append(("SUB.3", "error", "\\commentstrue is set; switch to \\commentsfalse before submitting"))
    for f, n, raw, code in rows:
        if re.search(r"\\todo\b|\bTODO\b|\bFIXME\b|\bXXX\b|\\(?:red|blue)\{", code):
            out.append(("SUB.3", "warn", f"{os.path.relpath(f, root)}:{n} visible note: {code.strip()[:80]}"))
    ncom = sum(1 for _, _, raw, code in rows if raw.strip().startswith("%") or (raw != code and raw[len(code):].strip()))
    if ncom:
        out.append(("SUB.3", "warn", f"{ncom} lines carry LaTeX % comments; they become public with the arXiv source "
                                    "(arxiv_latex_cleaner removes them)"))

    # files used: graphics and bib too
    for m in re.finditer(r"\\includegraphics\*?(?:\[[^\]]*\])?\{([^}]+)\}", allcode):
        for e in ("", ".pdf", ".png", ".jpg", ".jpeg", ".eps"):
            p = os.path.join(root, m.group(1).strip() + e)
            if os.path.isfile(p):
                used.add(os.path.abspath(p)); break
    for m in re.finditer(r"\\(?:bibliography|addbibresource)\{([^}]+)\}", allcode):
        for b in m.group(1).split(","):
            used.add(os.path.abspath(os.path.join(root, b.strip() if b.strip().endswith(".bib") else b.strip() + ".bib")))
    for m in re.finditer(r"\\(?:usepackage|documentclass)(?:\[[^\]]*\])?\{([^}]+)\}", allcode):
        for s in m.group(1).split(","):
            for e in (".sty", ".cls"):
                used.add(os.path.abspath(os.path.join(root, s.strip() + e)))
    m = re.search(r"\\bibliographystyle\{([^}]+)\}", allcode)
    if m:
        used.add(os.path.abspath(os.path.join(root, m.group(1).strip() + ".bst")))
    skip_ext = {".aux", ".log", ".out", ".bbl", ".blg", ".synctex.gz", ".fdb_latexmk", ".fls", ".toc", ".lof", ".lot"}
    unused = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if not x.startswith(".") and x not in ("paper_check", "__pycache__")]
        for fn in files:
            p = os.path.abspath(os.path.join(d, fn))
            ext = os.path.splitext(fn)[1].lower()
            if ext in (".tex", ".bib", ".pdf", ".png", ".jpg", ".jpeg", ".eps") and p not in used \
                    and p != os.path.splitext(os.path.abspath(a.tex))[0] + ".pdf" and ext not in skip_ext:
                unused.append(os.path.relpath(p, root))
    if unused:
        out.append(("P.4/SUB.3", "warn", f"{len(unused)} files not used by {os.path.basename(a.tex)} "
                                          f"(old versions, unused figures): {', '.join(sorted(unused)[:25])}"
                                          + (" ..." if len(unused) > 25 else "")))

    if "\\appendix" in allcode and not re.search(r"\\section\*\{\\Large Appendix\}", allcode):
        out.append(("AP.8", "hint", "consider starting the appendix with \\section*{\\Large Appendix}"))
    if "supplementary material" in allcode.lower():
        out.append(("AP.8", "hint", "call it 'Appendix' rather than 'supplementary material'"))

    print(f"# presubmit_check: {a.tex}\n")
    for rule, sev, msg in out:
        print(f"[{sev:5}] {rule:9} {msg}")
    print("\nManual: page limit exactly filled (SUB.1); venue LLM policy (LLM.2); widows (LA.1); "
          "appendix references exist (AP.4); arXiv comment field updated after acceptance (SUB.4).")
    if a.abstract:
        txt, warns = plain_abstract(rows)
        print("\n## Plain-text abstract (SUB.2)\n")
        print(txt or "(no abstract environment found)")
        for w in warns:
            print(f"\n[warn ] SUB.2     {w}")


if __name__ == "__main__":
    main()
