"""v11 analyses from outputs that already exist (docs/prereg_v6.zh-CN.md section 4; no GPU, no new decoding).

  rules     how often the four decision rules of si_qabc_cont (p5 = tau(q), gate, linlogit, seqb) would commit a different
            number of units on the same draft and queue, on the reads QABC (s0) made in v10's sentence-reset RealSI runs
            (qabc_v10/realsi_rules/dump, qrp5, windows <= 3 s); p5 at the unit level is Proposition 5 (unit u+1 survives
            iff log h(u) + logit tau <= log(pi(u) (1 - h(u)))), checked against the dump's own choice
  posthoc   v10's one-clock re-timing (generated/v10_talk.json) per read window, with the ASR-BLEU of the same runs
  irrev     irreversible deviations: units committed before a sentence's last read that lie beyond the common prefix of
            the sentence's committed translation and the same Thinker's whole-sentence translation (QABC: the adapted s0,
            si_v4/realsi_off_s0; LA2: the frozen Thinker, realsi_thinker_offline_check/base), per read window, on the
            committed blocks of the registered speech runs (talker seed 0); also by
            tercile of the sentence's word-order crossing (mBERT argmax alignment of RealSI's transcript and reference,
            SimAlign's ArgMax rule, layer 8; share of crossing link pairs)
  critical  rule-based checks of the committed translation: the numbers it contains (multiset) differ from the
            reference's / the whole-sentence translation's; a negation word on one side only
            (zh: 不 没 未 别 无 非; en: not no never n't none nobody nothing)
  axes      the three time axes of the registered speech gain (v10_decomp.json) side by side

Writes generated/v11_offline.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/v11_offline.py [rules posthoc irrev critical axes]
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import endpoints as ep  # noqa: E402

G = HERE.parent / "generated"
O = ep.ROOT / "eval_outputs/uniss_qwen3_omni_v1"
RATE = {"en2zh": 0.191, "zh2en": 0.339}
W6 = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
TAU_MAX = 0.9975
TAU0 = 1 / (1 + math.exp(-1.0))
MBERT = Path("/opt/dlami/nvme/jasonleeeli/cache/hf_v11/models--bert-base-multilingual-cased/snapshots/"
             "3f076fdb1ab68d5b2880cb87a0886f315b8146f8")


def units(text, zh):
    return [c for c in text if not c.isspace()] if zh else text.split()


def tau_of(w, q):
    return min(max(1 - (1 - TAU0) * max(0.0, w - max(0.0, q)) / w, TAU0), TAU_MAX)


def tau_rule(rule, w, q):
    if rule == "gate":
        return TAU_MAX if q >= w else TAU0
    if rule == "linlogit":
        b0, bm = math.log(TAU0 / (1 - TAU0)), math.log(TAU_MAX / (1 - TAU_MAX))
        return 1 / (1 + math.exp(-(b0 + (bm - b0) * min(1.0, q / w))))
    return tau_of(w, q)


def keep(rule, h, pi, w, q, rate):
    if rule == "seqb":
        a = 0
        while a < len(h) and 1 - h[a] > tau_of(w, q + rate * a):
            a += 1
        return a
    b = math.log(tau_rule(rule, w, q) / (1 - tau_rule(rule, w, q)))
    for u, (x, p) in enumerate(zip(h, pi)):
        if x > 0 and math.log(x) + b > math.log(max(p * (1 - x), 1e-300)):
            return u
    return len(h)


def rules(out):
    res = {}
    for d in ("en2zh", "zh2en"):
        n, states, diff, agree_dump = 0, Counter(), Counter(), 0
        for f in sorted((O / "qabc_v10/realsi_rules/dump").glob(f"blocks_{d}_w*_qrp5s0b1q*.jsonl")):
            w = float(re.search(r"_w([\d.]+)_", f.name).group(1))
            if w > 3:
                continue
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                q, h, pi = r["q_s"], r["h"], r["pi"]
                k = {rr: keep(rr, h, pi, w, q, RATE[d]) for rr in ("p5", "gate", "linlogit", "seqb")}
                n += 1
                states["q=0" if q <= 1e-9 else "0<q<D" if q < w else "q>=D"] += 1
                agree_dump += k["p5"] == r["keep"]
                for rr in ("gate", "linlogit", "seqb"):
                    diff[rr] += k[rr] != k["p5"]
        res[d] = {"reads": n, "states": {s: v / n for s, v in states.items()},
                  "differ_from_p5": {rr: v / n for rr, v in diff.items()}, "p5_matches_dump": agree_dump / n}
        print(d, res[d], flush=True)
    out["rules"] = res


def posthoc(out):
    from realsi_speech import FAMILIES, family
    talk = json.load(open(G / "v10_talk.json"))
    res = {}
    for d in ("en2zh", "zh2en"):
        rows = []
        for pol in ("LA2", "A0"):
            pts, _ = family(FAMILIES[pol][d], d)
            for w, runs in pts.items():
                idx = lambda r: np.arange(len(r["ids"]))  # noqa: E731
                lag, bleu = ep.point_score(runs, idx)
                st = talk[d]["stats"].get(f"{pol}|{w:g}")
                if st:
                    rows.append({"policy": pol, "w": w, "bleu": round(bleu, 2), "laal_seg": round(lag, 3),
                                 "laal_cont": round(st["laal_cont"] / 1000, 3), "wait": round(st["wait"], 2),
                                 "drift": round(st["drift"], 2), "tail": round(st["tail"], 1)})
        res[d] = rows
    out["posthoc"] = res


def crossing_scores(d):
    import torch
    from transformers import AutoModel, AutoTokenizer
    from experiments.uniss_qwen3_omni_v1.evaluation.si_infer import realsi_items
    tok = AutoTokenizer.from_pretrained(str(MBERT))
    model = AutoModel.from_pretrained(str(MBERT), output_hidden_states=True).eval()
    torch.set_num_threads(32)

    def words(text, zh):
        return [c for c in text if not c.isspace() and not re.match(r"[，。、！？；：,.!?;:\"'“”‘’（）()]", c)] if zh else \
            re.findall(r"[A-Za-z0-9']+", text)

    def emb(ws):
        enc = tok(ws, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            hs = model(**enc).hidden_states[8][0]
        wid = enc.word_ids()
        vec = []
        for i in range(len(ws)):
            sel = [j for j, x in enumerate(wid) if x == i]
            vec.append(hs[sel].mean(0) if sel else torch.zeros(hs.shape[1]))
        v = torch.stack(vec)
        return torch.nn.functional.normalize(v, dim=-1)

    zs, zt = d.startswith("zh"), d.endswith("zh")
    out = {}
    for it in realsi_items(d):
        s, t = words(it["src_text"], zs), words(it["trg_text"], zt)
        if len(s) < 2 or len(t) < 2:
            continue
        sim = emb(s) @ emb(t).T
        a = sim.argmax(1)
        b = sim.argmax(0)
        links = [(i, int(a[i])) for i in range(len(s)) if int(b[int(a[i])]) == i]
        pairs = [(x, y) for k, x in enumerate(links) for y in links[k + 1:]]
        cross = sum(1 for (i, j), (k, l) in pairs if (i - k) * (j - l) < 0)
        out[it["id"]] = cross / len(pairs) if pairs else 0.0
    return out


def registered(pol, d, w):
    """The committed blocks of the registered speech run (talker seed 0's run of v10's main table) at window w."""
    from realsi_speech import FAMILIES, family
    _, used = family(FAMILIES[pol][d], d)
    run = O / used[w][0] / "results.jsonl"
    for r in map(json.loads, open(run, encoding="utf-8")):
        yield {"id": r["id"], "translation": r["translated_text"], "blocks": r["blocks"]}


def irrev(out):
    res = {}
    for d in ("en2zh", "zh2en"):
        zh = d.endswith("zh")
        cr = crossing_scores(d)
        cut = np.percentile(list(cr.values()), [100 / 3, 200 / 3])
        terc = {k: int(np.searchsorted(cut, v, side="right")) for k, v in cr.items()}
        off = {"A0": {r["id"]: r["translation"] for r in map(json.loads, open(O / f"si_v4/realsi_off_s0/blocks_{d}_w60_sws0b0.jsonl", encoding="utf-8"))},
               "LA2": {r["id"]: r["translation"] for r in map(json.loads, open(O / f"realsi_thinker_offline_check/base/blocks_{d}_w60.jsonl", encoding="utf-8"))}}
        rows = []
        for pol in ("LA2", "A0"):
            for w in W6:
                tot, dev, by = 0, 0, {k: [0, 0] for k in range(3)}
                for r in registered(pol, d, w):
                    F = units(off[pol].get(r["id"], ""), zh)
                    C, early = [], 0
                    for b in r["blocks"]:
                        u = units(b["text"], zh)
                        if not b["final"]:
                            early = len(C) + len(u)
                        C += u
                    lcp = 0
                    while lcp < min(len(C), len(F)) and C[lcp] == F[lcp]:
                        lcp += 1
                    bad = max(0, early - lcp)
                    tot += early
                    dev += bad
                    if r["id"] in terc:
                        by[terc[r["id"]]][0] += early
                        by[terc[r["id"]]][1] += bad
                rows.append({"policy": pol, "w": w, "early_units": tot, "irrev_rate": dev / max(tot, 1),
                             "by_crossing_tercile": [b / max(a, 1) for a, b in (by[k] for k in range(3))]})
        res[d] = {"rows": rows, "crossing_cut": [float(x) for x in cut], "n_scored": len(cr)}
        print(d, [(x["policy"], x["w"], round(x["irrev_rate"], 3), [round(v, 3) for v in x["by_crossing_tercile"]]) for x in rows], flush=True)
    out["irrev"] = res


NEG = {"zh": re.compile(r"[不没未别无非]"), "en": re.compile(r"\b(not|no|never|none|nobody|nothing)\b|n't", re.I)}
NUM = re.compile(r"\d+(?:[.,]\d+)?|[零一二两三四五六七八九十百千万亿]+")


def nums(text, zh):
    if zh:
        return Counter(re.findall(r"\d+(?:[.,]\d+)?|[零一二两三四五六七八九十百千万亿]{1,}", text))
    return Counter(re.findall(r"\d+(?:[.,]\d+)?", text)) + Counter(
        w.lower() for w in re.findall(r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
                                      r"twenty|thirty|forty|fifty|hundred|thousand|million|billion)\b", text, re.I))


def critical(out):
    from experiments.uniss_qwen3_omni_v1.evaluation.si_infer import realsi_items
    res = {}
    for d in ("en2zh", "zh2en"):
        zh = d.endswith("zh")
        neg = NEG["zh" if zh else "en"]
        ref = {it["id"]: it["trg_text"] for it in realsi_items(d)}
        off = {"A0": {r["id"]: r["translation"] for r in map(json.loads, open(O / f"si_v4/realsi_off_s0/blocks_{d}_w60_sws0b0.jsonl", encoding="utf-8"))},
               "LA2": {r["id"]: r["translation"] for r in map(json.loads, open(O / f"realsi_thinker_offline_check/base/blocks_{d}_w60.jsonl", encoding="utf-8"))}}
        rows = []
        for pol in ("LA2", "A0"):
            for w in W6:
                c = Counter()
                for r in registered(pol, d, w):
                    hyp, rf, fo = r["translation"], ref.get(r["id"], ""), off[pol].get(r["id"], "")
                    c["n"] += 1
                    c["num_vs_ref"] += nums(hyp, zh) != nums(rf, zh)
                    c["num_vs_offline"] += nums(hyp, zh) != nums(fo, zh)
                    c["neg_vs_ref"] += bool(neg.search(hyp)) != bool(neg.search(rf))
                    c["neg_vs_offline"] += bool(neg.search(hyp)) != bool(neg.search(fo))
                rows.append({"policy": pol, "w": w, **{k: v / c["n"] for k, v in c.items() if k != "n"}, "n": c["n"]})
        res[d] = rows
    out["critical"] = res


def axes(out):
    dec = json.load(open(G / "v10_decomp.json"))
    res = {}
    for d in ("en2zh", "zh2en"):
        res[d] = {k: {"E1": dec[d][k]["E1"], "E1_p": dec[d][k]["E1_p"], "E1_ci": dec[d][k]["E1_ci"]}
                  for k in ("commit", "content", "speech")}
    out["axes"] = res


def m5(out):
    """Target shift of Theorem 2 (corollary in v11): on the dev reads of v10 (dev_rules dump, p5, windows <= 3 s), the stable
    length under the frozen Thinker's continuation (the labels the adapter learned from) and under the adapted one's:
    P(S0 != Stheta) and E|S0 - Stheta| (units), the two terms of the bound."""
    res = {}
    for d in ("en2zh", "zh2en"):
        n, ne, ad = 0, 0, 0.0
        for f in sorted((O / "qabc_v10/dev_rules/dump").glob(f"blocks_{d}_w*_qrp5s0b1q*.jsonl")):
            fz = O / "qabc_v10/dev_rules/frozen_labels" / f.name
            if not fz.exists():
                continue
            frozen = {(r["id"], r["t"]): r["full_units"] for r in map(json.loads, open(fz, encoding="utf-8"))}
            for r in map(json.loads, open(f, encoding="utf-8")):
                k = (r["id"], r["t"])
                if "full_units" not in r or k not in frozen:
                    continue
                lcp = lambda a, b: next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))  # noqa: E731
                s_t, s_0 = lcp(r["draft_units"], r["full_units"]), lcp(r["draft_units"], frozen[k])
                n += 1
                ne += s_t != s_0
                ad += abs(s_t - s_0)
        res[d] = {"reads": n, "p_differ": ne / max(n, 1), "mean_abs_diff_units": ad / max(n, 1),
                  "shift_term_over_Cerr": 2 * ne / max(n, 1) + ad / max(n, 1)}
        print(d, res[d], flush=True)
    out["m5"] = res


def main():
    todo = sys.argv[1:] or ["rules", "posthoc", "irrev", "critical", "axes", "m5"]
    p = G / "v11_offline.json"
    out = json.load(open(p)) if p.exists() else {}
    for k in todo:
        globals()[k](out)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("->", p)


if __name__ == "__main__":
    main()
