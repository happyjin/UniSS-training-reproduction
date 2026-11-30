"""change 69 addendum 3 (P1 on-policy calibration, report only): ASC theta 0.75 dev runs (pfb0, edev + cvdev) against counterfactual
finals frozen BEFORE each read's decision (v2fit/cfb, cf_decode --before). For every non-final read and every position i >= n of
the draft with a recorded posterior P_i: Y = [draft[:i+1] == cf[:i+1]], committed = i < n + cv_new.
Reports per direction: commit precision (mean Y over committed units), survival of uncommitted units, ECE (10 bins) / AUC / NLL of
P vs Y on all positions, reliability bins, survival in the band 0.6 <= P < 0.9, and the share of reads whose committed run
contains a non-surviving unit.
    PYTHONPATH=. <qwen3omni python> -m experiments.sst_hsmm_v1.v2_onpol --out <json>"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from experiments.sst_hsmm_v1 import hsmm_commit2 as H2
from experiments.sst_hsmm_v1.hsmm_dep import ece
from experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream import units

D0 = Path(__file__).resolve().parents[2] / "eval_outputs/sst_hsmm_v1"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refuse to overwrite {a.out}")
    res = {}
    for d, sp in (("en2zh", "heal_0.75"), ("zh2en", "base_0.75")):
        zh = d == "en2zh"
        cf = {}
        for f in glob.glob(str(D0 / "v2fit/cfb" / f"dev_*_{d}_*.jsonl")):
            for r in map(json.loads, open(f, encoding="utf-8")):
                if r["ok"]:
                    cf[(r["id"], int(r["t"]))] = units(r["cf"], zh)
        p, y, com, bad_reads, com_reads = [], [], [], 0, 0
        for f in glob.glob(str(D0 / "pfb0/dev/*" / f"run_{d}_*" / f"blocks_{d}_{sp}.jsonl")):
            for r in map(json.loads, open(f, encoding="utf-8")):
                n = 0
                for x in r["drafts"][:-1]:
                    if "lp0" not in x:
                        continue
                    c = x["cv_new"]
                    key = (r["id"], int(x["t"]))
                    P = x.get("P")
                    if key in cf and P:
                        du = units(x["draft"], zh)
                        L = H2.lcp(du, cf[key])
                        rb = False
                        for j, pi in enumerate(P):
                            i = n + j
                            if i >= len(du):
                                break
                            yy = int(i < L)
                            p.append(pi); y.append(yy); com.append(int(i < n + c))
                            rb |= (i < n + c and not yy)
                        if c > 0:
                            com_reads += 1; bad_reads += int(rb)
                    n += c
        p = np.clip(np.array(p, float), 1e-6, 1 - 1e-6); y = np.array(y, float); com = np.array(com, bool)
        band = (p >= 0.6) & (p < 0.9)
        bins = np.linspace(0, 1, 11); b = np.minimum((p * 10).astype(int), 9)
        res[d] = {"positions": int(len(p)), "committed_units": int(com.sum()), "commit_precision": float(y[com].mean()),
                  "uncommitted_survival": float(y[~com].mean()), "ece": ece(p, y), "auc": H2.auc(y, p),
                  "nll": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), "mean_p": float(p.mean()), "mean_y": float(y.mean()),
                  "band_0.6_0.9": [float(y[band].mean()), float(p[band].mean()), int(band.sum())],
                  "reliability": [(float(bins[k]), float(p[b == k].mean()), float(y[b == k].mean()), int((b == k).sum())) for k in range(10) if (b == k).any()],
                  "reads_with_commit": com_reads, "share_commit_reads_with_nonsurviving_unit": bad_reads / max(com_reads, 1)}
        print(d, json.dumps({k: v for k, v in res[d].items() if k != "reliability"}), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
