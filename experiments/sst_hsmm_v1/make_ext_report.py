"""change 70: p3<TAG>_report.sh = p3v2la2_report.sh with stage 1 replaced by copying external text blocks
(<EXT>/blocks_<d>_w1.jsonl); stages 2-7 (Kalman/AbS voice, U1T3 talker, ASR, metrics, dip player, p3_score) unchanged.
    python3 make_ext_report.py <TAG> <EXT dir>   (refuses to overwrite)"""
import sys
from pathlib import Path
T, EXT = sys.argv[1], sys.argv[2]
o = Path(f"p3{T}_report.sh")
if o.exists():
    raise SystemExit(f"exists {o}")
src = Path("p3v2la2_report.sh").read_text()
a = src.index("# 1. HSMM Thinker, 8 shards"); b = src.index('log "thinker done"\n') + len('log "thinker done"\n')
STAGE1 = '# 1. external blocks (change 70): copy <EXT>/blocks_<d>_w1.jsonl (same item order as the test items)\nif [ -z "$DRY" ]; then\n  for d in en2zh zh2en; do\n    mkdir -p $R/thinker_$d\n    $PYQ -I - $T/UE_abs/data/items_$d.jsonl $EXT/blocks_${d}_w1.jsonl $R/thinker_$d/blocks_${d}_w1.jsonl <<\'PY\' || die "copy blocks $d"\nimport json, sys\nids = [json.loads(l)["id"] for l in open(sys.argv[1], encoding="utf-8") if l.strip()]\nrows = [l for l in open(sys.argv[2], encoding="utf-8") if l.strip()]\nassert [json.loads(l)["id"] for l in rows] == ids, (len(rows), len(ids))\nopen(sys.argv[3], "x", encoding="utf-8").writelines(rows)\nprint(len(rows))\nPY\n  done\nfi\nlog "thinker done (external blocks from $EXT)"\n'
s = src[:a] + STAGE1 + src[b:]
s = s.replace("p3v2la2", "p3" + T).replace("\nR=eval_outputs", "\nEXT=" + EXT + "\nR=eval_outputs", 1)
s = s.replace("#!/usr/bin/env bash\n", "#!/usr/bin/env bash\n# change 70: test p3" + T + " = external blocks " + EXT + " through stages 2-7 of p3v2la2_report.sh (make_ext_report.py).\n", 1)
o.write_text(s)
print("wrote", o)
