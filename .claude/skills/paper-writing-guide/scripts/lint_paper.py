#!/usr/bin/env python3
"""Mechanical checks of a LaTeX paper against the Zhuang Liu Lab writing guide.

Usage:
    python3 lint_paper.py path/to/main.tex [--bib refs.bib ...] [--json]

Follows \\input / \\include, finds .bib files from \\bibliography / \\addbibresource,
and prints findings tagged with the guide's rule IDs (L.8, C.5, ...).
Severity: error = almost certainly wrong; warn = very likely worth changing;
hint = heuristic, needs human judgement. Standard library only, no network.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

# ---------------------------------------------------------------- loading


def strip_comment(line):
    """Remove a LaTeX % comment (keeps escaped \\%)."""
    out = []
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            out.append(line[i:i + 2])
            i += 2
            continue
        if c == "%":
            break
        out.append(c)
        i += 1
    return "".join(out)


def load_tex(path, seen=None, root=None):
    """Return a list of (file, lineno, raw_line, code_line) following \\input/\\include."""
    seen = seen if seen is not None else set()
    path = os.path.abspath(path)
    root = root or os.path.dirname(path)  # LaTeX resolves \\input against the main file's folder
    if path in seen or not os.path.exists(path):
        return []
    seen.add(path)
    base = os.path.dirname(path)
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, raw in enumerate(f, 1):
            raw = raw.rstrip("\n")
            code = strip_comment(raw)
            rows.append((path, n, raw, code))
            for m in re.finditer(r"\\(?:input|include|subfile)\{([^}]+)\}", code):
                name = m.group(1).strip()
                for d in (root, base):
                    cand = os.path.join(d, name)
                    cand = cand if cand.endswith(".tex") else cand + ".tex"
                    if os.path.exists(cand):
                        rows.extend(load_tex(cand, seen, root))
                        break
    return rows


def find_bibs(rows, main_dir):
    bibs = []
    for _, _, _, code in rows:
        for m in re.finditer(r"\\(?:bibliography|addbibresource)\{([^}]+)\}", code):
            for name in m.group(1).split(","):
                name = name.strip()
                p = os.path.join(main_dir, name if name.endswith(".bib") else name + ".bib")
                if os.path.exists(p):
                    bibs.append(p)
    return bibs


def parse_bib(path):
    """Very small BibTeX parser: returns list of dicts with type, key, fields, line."""
    text = open(path, encoding="utf-8", errors="replace").read()
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        etype = m.group(1).lower()
        if etype in ("comment", "string", "preamble"):
            continue
        start = m.end()
        depth, i = 1, start
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[start:i - 1]
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            j = fm.end()
            if j >= len(body):
                continue
            if body[j] == "{":
                d, k = 1, j + 1
                while k < len(body) and d:
                    d += {"{": 1, "}": -1}.get(body[k], 0)
                    k += 1
                val = body[j + 1:k - 1]
            elif body[j] == '"':
                k = body.find('"', j + 1)
                val = body[j + 1:k]
            else:
                val = re.match(r"[^,\n]*", body[j:]).group(0)
            fields.setdefault(fm.group(1).lower(), val.strip())
        entries.append({"type": etype, "key": m.group(2), "fields": fields,
                        "file": path, "line": text.count("\n", 0, m.start()) + 1})
    return entries


# ---------------------------------------------------------------- checks

findings = []


def add(rule, sev, where, msg):
    f, n = where if where else ("", 0)
    findings.append({"rule": rule, "severity": sev, "file": f, "line": n, "message": msg})


HYPE = r"novel|critical(?:ly)?|crucial(?:ly)?|great(?:ly)?|groundbreaking|remarkabl[ey]|unprecedented|revolutionary|outstanding|superior|impressive(?:ly)?|excellent"
AI_WORDS = (r"delv(?:e|es|ed|ing)|underscor(?:e|es|ed|ing)|showcas(?:e|es|ed|ing)|pivotal|intricate|realm|tapestry|"
            r"meticulous(?:ly)?|seamless(?:ly)?|commendabl[ey]|multifaceted|noteworthy|embark(?:s|ed)?|"
            r"harness(?:es|ed|ing)?|foster(?:s|ed|ing)?|paramount|plethora|myriad|elucidat(?:e|es|ed|ing)")
WORDY = {
    r"in order to": "to",
    r"is a (?:method|approach|technique|framework) that": "(verb directly)",
    r"due to the fact that": "because",
    r"a (?:large )?number of": "many / several",
    r"it is worth noting that|it should be noted that|it is important to note that": "(cut)",
    r"is able to|are able to": "can",
    r"in the case of": "for / in",
    r"with respect to": "for / on",
    r"make use of|makes use of": "use(s)",
}
CONTRACTION = r"\b\w+n't\b|\b(?:it|that|there|what|we|they|you|he|she|let)'(?:s|re|ll|ve|d)\b|\bI'm\b"
UNCITED_BELIEF = r"widely (?:believed|accepted|assumed|known)|commonly (?:assumed|believed|accepted)|it is well[- ]known|conventional wisdom"
ABBR_SKIP = set("GPU GPUs CPU CPUs AI ID IDs URL PDF RGB API APIs II III IV FLOPs FLOP TB GB MB KB US UK EU OK LaTeX MLP".split())


def iter_body(rows):
    """Yield rows after \\begin{document} (or all rows if there is none)."""
    started = not any("\\begin{document}" in r[3] for r in rows)
    for r in rows:
        if "\\begin{document}" in r[3]:
            started = True
            continue
        if "\\end{document}" in r[3]:
            break
        if started:
            yield r


def strip_math(s):
    s = re.sub(r"\$[^$]*\$", " MATH ", s)
    s = re.sub(r"\\\(.*?\\\)", " MATH ", s)
    return s


def check_lines(body):
    dash_hits = []
    for f, n, raw, code in body:
        if not code.strip():
            continue
        text = strip_math(code)
        lw = text.lower()
        for m in re.finditer(CONTRACTION, text, re.I):
            add("L.8", "error", (f, n), f"contraction '{m.group(0)}' -> write it out")
        for m in re.finditer(r"\b(" + HYPE + r")\b", text, re.I):
            add("L.2", "warn", (f, n), f"self-praising word '{m.group(0)}' (fine only if not describing your own work)")
        for m in re.finditer(r"\b(" + AI_WORDS + r")\b", text, re.I):
            add("L.6", "warn", (f, n), f"cliche / AI-sounding word '{m.group(0)}' -> plain, specific word")
        for pat, rep in WORDY.items():
            for m in re.finditer(r"\b(" + pat + r")\b", lw):
                add("L.1", "warn", (f, n), f"wordy '{m.group(0)}' -> {rep}")
        for m in re.finditer(r"\b(e\.g\.|i\.e\.)(?!,)(?!\})", text):
            add("L.10", "error", (f, n), f"'{m.group(1)}' must be followed by a comma")
        for m in re.finditer(r"(?<![\w.])(eg|ie|e\.g|i\.e)(?=[\s,])(?!\.)", text):
            add("L.10", "error", (f, n), f"'{m.group(1)}' -> write 'e.g.,' / 'i.e.,' with periods")
        for m in re.finditer(UNCITED_BELIEF, lw):
            if "\\cite" not in code:
                add("L.5", "warn", (f, n), f"'{m.group(0)}' without a citation on this line")
        # dashes: --- and -- outside numeric ranges, plus unicode dashes
        for m in re.finditer(r"(?<!-)---(?!-)|(?<![\d-])--(?![\d-])|\u2014|\u2013", text):
            dash_hits.append((f, n, m.group(0)))
        for m in re.finditer(r"\b\d+\.\d{2,}\s*\\%", text):
            add("F.6", "hint", (f, n), f"'{m.group(0)}' -> one decimal is usually enough (e.g., 81.2%)")
        # citation spacing / form
        for m in re.finditer(r"[A-Za-z0-9)\]]\\cite[pt]?\*?(?:\[[^\]]*\])*\{", code):
            add("C.8", "error", (f, n), "no space before citation (use '~\\cite' or ' \\cite')")
        for m in re.finditer(r"(?:^|[.!?]\s+)\\citep\{", code):
            add("C.5", "hint", (f, n), "\\citep starts a sentence; if the citation is the subject use \\citet")
        for m in re.finditer(r"\b(?:work|works|methods?|studies|papers?|approaches|models?)\s*~?\\citet\{[^}]*\}\s*[.,;)]", code):
            add("C.5", "hint", (f, n), "\\citet after a noun at clause end; if removing it keeps the sentence complete use \\citep")
        if re.search(r"\\subsubsection\b", code):
            add("S.12", "warn", (f, n), "do not use \\subsubsection")
    if len(dash_hits) > 3:
        locs = ", ".join(f"{os.path.basename(f)}:{n}" for f, n, _ in dash_hits[:12])
        add("F.2", "warn", (dash_hits[0][0], dash_hits[0][1]),
            f"{len(dash_hits)} dashes ('---', '--', em/en dash) outside number ranges; keep at most a couple. At: {locs}")


def check_structure(body):
    # sections and their subsections
    sections = []  # (title, where, n_sub, subs_where)
    for f, n, _, code in body:
        m = re.search(r"\\section\*?\{([^}]*)\}", code)
        if m:
            sections.append([m.group(1), (f, n), 0, []])
        elif re.search(r"\\subsection\*?\{", code) and sections:
            sections[-1][2] += 1
            sections[-1][3].append((f, n))
    for title, where, nsub, subs in sections:
        if nsub == 1:
            add("S.12", "warn", subs[0], f"section '{title}' has a single subsection; merge it or add another")
        if re.search(r"related", title, re.I) and nsub:
            add("S.9", "warn", subs[0], f"related work '{title}' uses \\subsection; use \\paragraph{{}} per topic")
    titles = [t.lower() for t, *_ in sections]
    if any("related" in t for t in titles) and any(t.startswith("intro") for t in titles):
        ri = next(i for i, t in enumerate(titles) if "related" in t)
        ii = next(i for i, t in enumerate(titles) if t.startswith("intro"))
        if ri == ii + 1:
            add("S.8", "hint", sections[ri][1], "related work right after the introduction; the guide prefers it before the conclusion")
    for t, where, *_ in sections:
        if re.fullmatch(r"\s*conclusions?\s*", t, re.I):
            add("S.10", "hint", where, "consider 'Conclusion and Discussion' and add implications beyond the abstract")
    # abstract length
    text, start, inside = [], None, False
    for f, n, _, code in body:
        if "\\begin{abstract}" in code:
            inside, start = True, (f, n)
            continue
        if "\\end{abstract}" in code:
            break
        if inside:
            text.append(code)
    if start:
        words = len(re.findall(r"[A-Za-z][\w-]*", strip_math(" ".join(text))))
        if words > 250:
            add("S.3", "warn", start, f"abstract has ~{words} words (> ~18 single-column lines); shorter is often better")
    # paragraph lengths (heuristic, prose only); display math continues the paragraph
    para, pstart, float_depth, math_depth = [], None, 0, 0
    float_env = r"figure\*?|table\*?|tabular\*?|algorithm\*?|itemize|enumerate|description|lstlisting|verbatim|abstract|wrapfigure|minipage|thebibliography|tcolorbox"
    math_env = r"equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?|displaymath"

    def flush():
        if not para:
            return
        txt = " ".join(para)
        txt = re.sub(r"\\(?:cite\w*|ref|cref|Cref|eqref|label|input|include|vspace|hspace|newpage|clearpage)\*?(?:\[[^\]]*\])*(?:\{[^}]*\})?", " ", txt)
        txt = re.sub(r"\\(?:section|subsection|paragraph)\*?\{[^}]*\}", " ", txt)
        words = len(re.findall(r"[A-Za-z][\w-]*", strip_math(re.sub(r"\\[a-zA-Z]+", " ", txt))))
        if 5 <= words < 30:
            add("S.2", "hint", pstart, f"short paragraph (~{words} words, < 3 lines); merge with a neighbour")
        elif words > 230:
            add("S.1/S.2", "hint", pstart, f"long paragraph (~{words} words); one point per paragraph, split it")

    for f, n, _, code in body:
        if re.search(r"\\begin\{(" + float_env + r")\}", code):
            if float_depth == 0:
                flush(); para.clear(); pstart = None
            float_depth += 1
        if re.search(r"\\begin\{(" + math_env + r")\}|^\s*\\\[", code):
            math_depth += 1
        if float_depth == 0 and math_depth == 0:
            if not code.strip() or re.match(r"\s*\\(section|subsection|appendix|maketitle)\b", code):
                flush(); para.clear(); pstart = None
            else:
                if pstart is None:
                    pstart = (f, n)
                para.append(code)
        if re.search(r"\\end\{(" + math_env + r")\}|\\\]\s*$", code):
            math_depth = max(0, math_depth - 1)
        if re.search(r"\\end\{(" + float_env + r")\}", code):
            float_depth = max(0, float_depth - 1)
    flush()


def check_consistency(body):
    words = Counter()
    where_first = {}
    for f, n, _, code in body:
        text = re.sub(r"\\(?:cite\w*|ref|cref|Cref|eqref|label|url|href|includegraphics|input|include|begin|end|usepackage|newcommand|renewcommand)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", code)
        text = strip_math(re.sub(r"\\\w+", " ", text))
        for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", text):
            lw = w.lower()
            words[lw] += 1
            where_first.setdefault(lw, (f, n))
    for w in list(words):
        if "-" in w:
            closed = w.replace("-", "")
            spaced = w.replace("-", " ")
            if words.get(closed):
                add("F.1", "warn", where_first[w], f"inconsistent spelling: '{w}' ({words[w]}x) vs '{closed}' ({words[closed]}x)")
    # italic e.g. mixed with plain
    ital = plain = 0
    for _, _, _, code in body:
        ital += len(re.findall(r"\\(?:emph|textit)\{(?:e\.g\.|i\.e\.)", code))
        plain += len(re.findall(r"(?<!\{)\b(?:e\.g\.|i\.e\.)", code))
    if ital and plain:
        add("F.1", "warn", None, f"'e.g.'/'i.e.' is italic {ital}x and plain {plain}x; pick one")
    # first use of abbreviations
    seen = set()
    for f, n, _, code in body:
        if re.search(r"\\(?:section|subsection|caption|title|label|ref|cite)", code) and not code.strip()[:1].isalpha():
            pass
        text = strip_math(re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{[^}]*\}", " ", code))
        for m in re.finditer(r"\b([A-Z][A-Za-z]*[A-Z][A-Za-z]*s?)\b", text):
            ab = m.group(1)
            if ab in seen or ab in ABBR_SKIP or not re.fullmatch(r"[A-Z]{2,6}s?", ab):
                continue
            seen.add(ab)
            ctx = text[max(0, m.start() - 2):m.end() + 1]
            if not ctx.startswith("(") and "(" + ab + ")" not in text:
                add("L.9", "hint", (f, n), f"first use of '{ab}' is not expanded (write the full name, then '({ab})')")


def check_refs(rows, aux=None):
    labels, refs = {}, defaultdict(list)
    if aux and os.path.exists(aux):  # labels from files loaded through macros, e.g. \input{\dir/tab}
        for m in re.finditer(r"\\newlabel\{([^}]+)\}", open(aux, encoding="utf-8", errors="replace").read()):
            labels.setdefault(m.group(1), (aux, 0))
    for f, n, _, code in rows:
        for m in re.finditer(r"\\label\{([^}]+)\}", code):
            labels.setdefault(m.group(1), (f, n))
        for m in re.finditer(r"\\(?:ref|cref|Cref|autoref|eqref|pageref)\{([^}]+)\}", code):
            for k in m.group(1).split(","):
                refs[k.strip()].append((f, n))
    for k, locs in refs.items():
        if k not in labels:
            add("AP.4", "error", locs[0], f"reference to undefined label '{k}'")
    return labels, refs


def check_bib(rows, bibs, years_by_key):
    cited = defaultdict(list)
    for f, n, _, code in rows:
        for m in re.finditer(r"\\(?:cite|citet|citep|citealt|citealp|citeauthor|citeyear|nocite)\*?(?:\[[^\]]*\])*\{([^}]+)\}", code):
            keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
            for k in keys:
                cited[k].append((f, n))
            yrs = [years_by_key.get(k) for k in keys]
            if len(keys) > 1 and all(yrs):
                ints = [int(re.sub(r"\D", "", y)[:4] or 0) for y in yrs]
                if ints != sorted(ints):
                    add("C.9", "hint", (f, n), f"multi-citation not in time order: {list(zip(keys, ints))}")
    entries = [e for b in bibs for e in parse_bib(b)]
    if not bibs:
        add("C.*", "hint", None, "no .bib file found; pass --bib to check references")
        return
    keys = Counter(e["key"] for e in entries)
    for k, c in keys.items():
        if c > 1:
            e = next(e for e in entries if e["key"] == k)
            add("C.7", "error", (e["file"], e["line"]), f"duplicate bib key '{k}' ({c}x)")
    by_title = defaultdict(list)
    for e in entries:
        t = re.sub(r"[^a-z0-9]", "", e["fields"].get("title", "").lower())
        if t:
            by_title[t].append(e)
    for t, es in by_title.items():
        if len({e["key"] for e in es}) > 1 and any(e["key"] in cited for e in es):
            add("C.7", "error", (es[0]["file"], es[0]["line"]),
                f"same title under different keys: {sorted({e['key'] for e in es})}")
    by_key = {e["key"]: e for e in entries}
    n_cited = 0
    for k, locs in cited.items():
        if k == "*":
            continue
        if k not in by_key:
            add("C.2", "error", locs[0], f"cited key '{k}' not found in .bib")
            continue
        n_cited += 1
        e = by_key[k]
        fl = e["fields"]
        w = (e["file"], e["line"])
        for fld in ("pages", "volume", "number", "publisher", "address", "editor", "isbn", "doi", "month"):
            if fld in fl:
                add("C.6", "hint", w, f"'{k}': drop the '{fld}' field")
                break
        bt = fl.get("booktitle", "")
        if re.search(r"proceedings|conference|international|workshop on", bt, re.I):
            add("C.6", "warn", w, f"'{k}': booktitle '{bt[:60]}' -> short venue name (e.g., CVPR, ICML)")
        venue = (fl.get("journal", "") + " " + bt).lower()
        if "arxiv" in venue or "corr" in venue.split():
            if e["type"] != "article":
                add("C.6", "warn", w, f"'{k}': arXiv paper should be @article")
            add("C.6", "hint", w, f"'{k}': arXiv entry; check whether a published version exists and cite that")
        elif e["type"] == "article" and "booktitle" in fl:
            add("C.6", "warn", w, f"'{k}': conference paper should be @inproceedings")
        for fld in ("title", "author", "year"):
            if fld not in fl:
                add("C.2", "error", w, f"'{k}': missing '{fld}'")
    add("C.3", "info", None, f"{n_cited} distinct references cited (guide reference point: 60+, 90+ for mainstream topics)")
    unused = [k for k in by_key if k not in cited]
    if unused and not any(k == "*" for k in cited):
        add("C.*", "info", None, f"{len(unused)} bib entries are never cited (fine for BibTeX, but check for leftovers)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tex", help="main .tex file")
    ap.add_argument("--bib", nargs="*", default=None, help=".bib file(s); default: from \\bibliography")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--min", choices=["hint", "warn", "error"], default="hint", help="lowest severity to print")
    a = ap.parse_args()
    rows = load_tex(a.tex)
    if not rows:
        sys.exit(f"cannot read {a.tex}")
    main_dir = os.path.dirname(os.path.abspath(a.tex))
    bibs = a.bib if a.bib is not None else find_bibs(rows, main_dir)
    years = {e["key"]: e["fields"].get("year", "") for b in bibs for e in parse_bib(b)}
    body = list(iter_body(rows))
    check_lines(body)
    check_structure(body)
    check_consistency(body)
    check_refs(rows, os.path.splitext(os.path.abspath(a.tex))[0] + ".aux")
    check_bib(rows, bibs, years)

    order = {"error": 0, "warn": 1, "hint": 2, "info": 3}
    floor = order[a.min]
    shown = [x for x in findings if order[x["severity"]] <= floor or x["severity"] == "info"]
    shown.sort(key=lambda x: (order[x["severity"]], x["rule"], x["file"], x["line"]))
    if a.json:
        print(json.dumps(shown, indent=1, ensure_ascii=False))
        return
    rel = lambda p: os.path.relpath(p, main_dir) if p else "-"
    cnt = Counter(x["severity"] for x in shown)
    print(f"# lint_paper: {a.tex}")
    print(f"files: {len({r[0] for r in rows})} tex, {len(bibs)} bib | "
          f"error {cnt['error']}, warn {cnt['warn']}, hint {cnt['hint']}\n")
    groups = defaultdict(list)
    for x in shown:
        groups[(x["severity"], x["rule"], re.sub(r"'[^']*'", "'...'", x["message"]))].append(x)
    done = set()
    for x in shown:
        g = (x["severity"], x["rule"], re.sub(r"'[^']*'", "'...'", x["message"]))
        if g in done:
            continue
        items = groups[g]
        if len(items) > 5:  # collapse repetitive findings into one line
            done.add(g)
            locs = ", ".join((re.findall(r"'([^']*)'", y["message"]) or [""])[0] or f"{os.path.basename(y['file'])}:{y['line']}"
                             for y in items[:10])
            more = f", ... (+{len(items) - 10})" if len(items) > 10 else ""
            print(f"[{x['severity']:5}] {x['rule']:7} {len(items)}x {g[2]}  -> {locs}{more}")
            continue
        loc = f"{rel(x['file'])}:{x['line']}" if x["line"] else rel(x["file"])
        print(f"[{x['severity']:5}] {x['rule']:7} {loc:28} {x['message']}")


if __name__ == "__main__":
    main()
