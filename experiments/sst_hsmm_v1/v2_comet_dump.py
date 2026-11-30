"""change 69 P1-F: COMET dump for the v2 systems (= pf_comet_dump rows {sys, dir, cell, id, src, ref, asr, text}) with external systems
(ext:<run dir>, ext_score per_item) loaded as in v2_boot. Items = common to all listed systems, minus the p3_score drops / OBSI
exclusions. Score with experiments/sst_hsmm_v1/pf_comet_score.py (venvs/comet).
    PYTHONPATH=. <qwen3omni python> -m experiments.sst_hsmm_v1.v2_comet_dump --out <jsonl> <sys> ..."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.mist_w3po_v1.voicecond.combo_score import jl
from experiments.mist_w3po_v1.voicecond.test_score import EXCL
from experiments.sst_hsmm_v1 import p3_score as PS
from experiments.sst_hsmm_v1.v2_boot import load


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("sys", nargs="+")
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refuse to overwrite {a.out}")
    first = next(s for s in a.sys if s not in ("B_b", "N") and not s.startswith("ext:"))
    rows = []
    for d in PS.DIRS:
        meta = {m["id"]: m for m in jl(PS.T / "data" / f"meta_{d}.jsonl")}
        it = {r["id"]: r for r in jl(PS.T / "data" / f"items_{d}.jsonl")}
        P = {s: load(s, d, first) for s in a.sys}
        common = set.intersection(*[set(p) for p in P.values()]) - PS.DROP
        for cell in PS.CELLS:
            ids = sorted(i for i in common if f"{meta[i]['set']}/{meta[i]['cond']}" == cell
                         and not (meta[i]["set"] == "obsi" and meta[i]["pair"] in EXCL[d]))
            for s in a.sys:
                for i in ids:
                    rows.append({"sys": s, "dir": d, "cell": cell, "id": i, "src": it[i]["src_text"], "ref": it[i]["translation"],
                                 "asr": P[s][i]["asr"] or "", "text": P[s][i]["text"] or ""})
            print(d, cell, len(ids), flush=True)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("rows", len(rows))


if __name__ == "__main__":
    main()
