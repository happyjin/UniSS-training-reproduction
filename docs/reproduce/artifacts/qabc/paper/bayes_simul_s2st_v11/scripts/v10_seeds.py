"""v10, prereg_v5 sections 1-2: the confirmatory tests.

C1  QABC (b0 = 1, SDR) with adapter seeds s0-s4 against LA2, 15 windows: per-seed E1/E2, seed mean, worst seed, and the
    seed x sentence bootstrap (v10_stats.multi_seed), on RealSI speech (talker seeds 0 and 1 for every adapter seed, s0
    included: prereg v5 amendment 1; LA2 keeps its three), ACL60/60 text and (secondary)
    RealSI committed text; also the seed x talk bootstrap. Holm over the three registered test sets for the seed-mean E1
    and, separately, E2.
C2  s0 QABC against the s0 binary queue gate (same posterior, same tracked queue), E1/E2 over the 15 windows; Holm over
    the three test sets.
s0 is the registered A0 (realsi_speech.py / realsi_text.py / the v8 mixed-server ACL curve); s1's RealSI text grid is
si_v4/realsi_grid_s1; everything else is under eval_outputs/uniss_qwen3_omni_v1/qabc_v10. A seed whose runs are not all
there yet is left out and listed under "missing". Writes generated/v10_seeds.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v10/scripts/v10_seeds.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from endpoints import ROOT, speech_run  # noqa: E402
from realsi_speech import FAMILIES, complete, family  # noqa: E402
from realsi_text import POLICIES, points  # noqa: E402
from v7_extras import acl_family, acl_family15, holm  # noqa: E402
import v10_stats as vs  # noqa: E402

GEN = HERE.parent / "generated"
O = ROOT / "eval_outputs/uniss_qwen3_omni_v1"
O10 = O / "qabc_v10"
W15 = [0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
R = {"en2zh": "0.191", "zh2en": "0.339"}
SEEDS = ["s0", "s1", "s2", "s3", "s4"]
RX = re.compile(r"system_(.+?)(?:-seed(\d+))?(?:-r\d+)?_m([\d.]+)$")


def v10_speech(name, d, talker=(0, 1)):
    """{window: [run per talker seed]} of O10/speech/system_<name>[-zh][-seed<k>][-r<n>]_m<w>/_<d>/realsi_<d>; -r<n> is a
    re-run of a job whose engine failed to start; per window and talker seed the most recent complete run counts."""
    nm = name if d == "en2zh" else f"{name}-zh"
    best = {}
    for p in sorted((O10 / "speech").glob("system_*")):
        m = RX.match(p.name)
        if not m or m.group(1) != nm:
            continue
        run = p / f"_{d}" / f"realsi_{d}"
        if complete(run):
            key = (float(m.group(3)), int(m.group(2) or 0))
            if key[1] not in talker:
                continue
            t = (run / "asr_speech.jsonl").stat().st_mtime
            if key not in best or t > best[key][0]:
                best[key] = (t, run)
    pts = {}
    for (w, _), (_, run) in sorted(best.items()):
        pts.setdefault(w, []).append(speech_run(run))
    return dict(sorted(pts.items()))


def full(pts, n_runs):
    return len(pts) == len(W15) and all(len(v) == n_runs for v in pts.values())


def s0_talker(d, talker=(0, 1)):
    """The registered s0 runs restricted to the given talker seeds (prereg v5 amendment 1)."""
    import re as _re
    pts, used = family(FAMILIES["A0"][d], d)
    out = {}
    for w, runs in used.items():
        keep = [r for r, u in zip(pts[w], runs) if int((_re.search(r"-seed(\d+)", u) or [0, 0])[1]) in talker]
        out[w] = keep
    return out


def speech_seeds(d):
    out = {"s0": s0_talker(d)}
    for s in SEEDS[1:]:
        out[s] = v10_speech(f"v10{s}-q-b1", d)
    return out


def text_seeds(d):
    out = {"s0": points(POLICIES["A0"], d), "s1": points([(O / "si_v4/realsi_grid_s1", "_sws1b1q{r}")], d)}
    for s in SEEDS[2:]:
        out[s] = points([(O10 / f"realsi_grid_{s}", f"_sw{s}b1q{{r}}")], d)
    return out


def acl_seeds():
    p = r"blocks_en2zh_w([\d.]+)_sw{s}b1q0\.191\.seg\.json"
    out = {"s0": acl_family15(r"blocks_en2zh_w([\d.]+)_swop1b1q0\.191\.seg\.json")}
    for s in SEEDS[1:]:
        out[s] = acl_family(O10 / f"acl_{s}" / "seg", p.format(s=s))
    return out


def acl_talks():
    return {i: json.loads(l)["talk"] for i, l in enumerate(open(ROOT / "data/acl6060_dev_v1/refs.jsonl", encoding="utf-8"))}


def c1(base, seeds, n_runs, clusters):
    ok = {s: v for s, v in seeds.items() if full(v, n_runs)}
    missing = sorted(set(seeds) - set(ok))
    pts = {s: list(v.values()) for s, v in ok.items()}
    r = {"missing": missing, "sentence": vs.multi_seed(list(base.values()), pts, B=1000)}
    r["talk"] = vs.multi_seed(list(base.values()), pts, B=1000, clusters=clusters)
    return r


def main():
    out = {"C1": {}, "C2": {}}
    for d in ("en2zh", "zh2en"):
        la2 = family(FAMILIES["LA2"][d], d)[0]
        cl = {k: k.rsplit("_", 1)[0] for p in la2.values() for run in p for k in run["ids"]}
        sp = speech_seeds(d)
        out["C1"][f"realsi_speech_{d}"] = c1(la2, sp, 2, cl)
        out["C1"][f"realsi_text_{d}"] = c1(points(POLICIES["LA2"], d), text_seeds(d), 1, cl)
        qb = v10_speech("v10qb-q-b1", d)
        if full(qb, 2):
            out["C2"][f"realsi_speech_{d}"] = vs.multi_seed(list(qb.values()), {"s0": list(sp["s0"].values())}, B=1000)
    acl = acl_seeds()
    out["C1"]["acl"] = c1(acl_family15(r"blocks_en2zh_w([\d.]+)\.seg\.json"), acl, 1, acl_talks())
    qb = acl_family(O10 / "acl_qb" / "seg", r"blocks_en2zh_w([\d.]+)_sws0b1qb0\.191\.seg\.json")
    if full(qb, 1):
        out["C2"]["acl"] = vs.multi_seed(list(qb.values()), {"s0": list(acl["s0"].values())}, B=1000)
    tests = ["realsi_speech_en2zh", "realsi_speech_zh2en", "acl"]
    for e in ("E1", "E2"):
        ps = [out["C1"][t]["sentence"][f"{e}_mean_p"] for t in tests]
        for t, a in zip(tests, holm(ps)):
            out["C1"][t]["sentence"][f"{e}_mean_p_holm"] = a
        if all(t in out["C2"] for t in tests):
            ps = [out["C2"][t][f"{e}_mean_p"] for t in tests]
            for t, a in zip(tests, holm(ps)):
                out["C2"][t][f"{e}_mean_p_holm"] = a
    for t, v in out["C1"].items():
        s = v["sentence"]
        print("C1", t, "seeds", s["seeds"], "missing", v["missing"], f"E1 mean {s['E1_mean']:+.3f} CI {s['E1_mean_ci']} p "
              f"{s['E1_mean_p']} holm {s.get('E1_mean_p_holm')} worst {s['E1_worst']:+.3f} sd {s['E1_sd']:.3f} | E2 "
              f"{s['E2_mean']:+.3f} p {s['E2_mean_p']} | talk p {v['talk']['E1_mean_p']}",
              {k: round(x["E1"], 3) for k, x in s["per_seed"].items()}, flush=True)
    for t, s in out["C2"].items():
        print("C2", t, f"E1 {s['E1_mean']:+.3f} CI {s['E1_mean_ci']} p {s['E1_mean_p']} holm {s.get('E1_mean_p_holm')} | "
              f"E2 {s['E2_mean']:+.3f} p {s['E2_mean_p']}", flush=True)
    (GEN / f"v10_seeds{'_' + sys.argv[1] if len(sys.argv) > 1 else ''}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
