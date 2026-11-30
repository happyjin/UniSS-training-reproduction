"""change 69 (ICLR v2): build hsc31_si_thinker.py from hsc30_si_thinker.py (not modified) by exact, asserted replacements.
New flags: --policy (baseline commit rules on the same drafts / views / verifier / healing), --mask-cert, --const-rel
(69-F ablations), params files with "kind" != hsmm (69-B supervised survival models via survmodels.py).
    python3 experiments/sst_hsmm_v1/make_hsc31.py        (refuses to overwrite hsc31)"""
from pathlib import Path

D = Path(__file__).resolve().parent
src = (D / "hsc30_si_thinker.py").read_text(encoding="utf-8")
dst = D / "hsc31_si_thinker.py"
if dst.exists():
    raise SystemExit(f"refuse to overwrite {dst}")


def rep(old, new, s):
    assert s.count(old) == 1, (s.count(old), old[:80])
    return s.replace(old, new)


s = src
s = rep('"""sst_hsmm_v1 change 67 / 68: a copy of hsc22_si_thinker.py (not modified) with\n',
        '"""sst_hsmm_v1 change 69 (ICLR v2): a copy of hsc30_si_thinker.py (not modified) with\n'
        '--policy P (--mode hsc only): the commit cut of every non-final read is replaced by a baseline rule computed on the SAME\n'
        'drafts, views, verifier output and healed prompts (the HSMM posterior is still computed and recorded):\n'
        '  la2 = max(n, agreed); la3 = max(n, min(agreed, LCP(d, d_{t-2}))); la2cv = max(n, min(agreed, cv));\n'
        '  holdk = max(n, len(d) - k), k = the spec theta (heal@4 -> k = 4); gate_sup = max(n, min(max(agreed, sv0), cv));\n'
        '  gate_joint = gate_sup with sv = min(sv0, n + #leading units of d0 with unit lp > log 0.5, the same for d_sap)\n'
        '  (lp-based equivalent of svc2 conf); oracle = max(n, LCP(d, units(committed + greedy continuation of the same healed\n'
        '  prompt on the WHOLE audio))) (analysis upper bound, uses the future); hsmm = unchanged.\n'
        '--mask-cert a,v,sq,qN: those certificates are fed to the posterior as missing (NA); --const-rel: r = vad = 1.\n'
        '--params with "kind" in (lr, mlp, gru): posterior = survmodels.posterior (the file still carries dirs/params for loading).\n'
        'Original header follows.\n'
        'sst_hsmm_v1 change 67 / 68: a copy of hsc22_si_thinker.py (not modified) with\n', s)
s = rep('    ap.add_argument("--ctx", type=int, default=0, help="change 68: previous N final outputs of the same session in the prompt")\n',
        '    ap.add_argument("--ctx", type=int, default=0, help="change 68: previous N final outputs of the same session in the prompt")\n'
        '    ap.add_argument("--policy", default="hsmm", choices=("hsmm", "la2", "la3", "la2cv", "holdk", "gate_sup", "gate_joint", "oracle"),\n'
        '                    help="change 69: commit rule on the same drafts")\n'
        '    ap.add_argument("--mask-cert", default="", help="change 69-F: comma list of a,v,sq,qN fed as missing")\n'
        '    ap.add_argument("--const-rel", action="store_true", help="change 69-F: reliability inputs r = vad = 1")\n', s)
s = rep('        print("posterior module:", HN.__name__, flush=True)\n',
        '        SMK = json.load(open(args.params)).get("kind", "hsmm")       # change 69-B: supervised survival models\n'
        '        if SMK != "hsmm":\n'
        '            from experiments.sst_hsmm_v1 import survmodels as SMOD\n'
        '            SMM = SMOD.load(json.load(open(args.params)))\n'
        '            POST = lambda seq_, inp_: SMOD.posterior(SMM, seq_, inp_)\n'
        '        else:\n'
        '            POST = lambda seq_, inp_: HN.posterior_stable(seq_, inp_, HP)\n'
        '        print("posterior module:", HN.__name__, "kind", SMK, "policy", args.policy, "mask", args.mask_cert, "const_rel", args.const_rel, flush=True)\n'
        '    MASK = set(x_ for x_ in args.mask_cert.split(",") if x_)\n'
        '    assert MASK <= set(HC.KEYS), MASK\n'
        '    assert args.policy == "hsmm" or args.mode == "hsc", "--policy needs --mode hsc"\n', s)
s = rep('                        r_t, vad_t = HN.rel_vad(it["audio"][(t_ - 1000) * 16: t_ * 16], it["v1"][t_][-16000:])\n'
        '                        for i_, o_ in obs.items():\n',
        '                        r_t, vad_t = HN.rel_vad(it["audio"][(t_ - 1000) * 16: t_ * 16], it["v1"][t_][-16000:])\n'
        '                        if args.const_rel:                             # change 69-F\n'
        '                            r_t, vad_t = 1.0, 1.0\n'
        '                        for i_, o_ in obs.items():\n'
        '                            if MASK:                                   # change 69-F: masked certificates are missing\n'
        '                                o_ = tuple(HC.NA[kk_] if kk_ in MASK else o_[jj_] for jj_, kk_ in enumerate(HC.KEYS))\n', s)
s = rep('P_ = [HN.posterior_stable(it["H"][i_][0], it["H"][i_][1], HP) for i_ in range(n, len(draft))]',
        'P_ = [POST(it["H"][i_][0], it["H"][i_][1]) for i_ in range(n, len(draft))]', s)
s = rep('                        rec.update(P=[round(float(x), 3) for x in P_], r=round(r_t, 3), theta_t=th_)\n',
        '                        rec.update(P=[round(float(x), 3) for x in P_], r=round(r_t, 3), theta_t=th_)\n'
        '                        if args.policy != "hsmm":                      # change 69: baseline rules on the same drafts\n'
        '                            if args.policy == "la2":\n'
        '                                cut = max(n, agreed)\n'
        '                            elif args.policy == "la3":\n'
        '                                cut = max(n, min(agreed, lcp(draft, it["prev2"]) if it.get("prev2") is not None else 0))\n'
        '                            elif args.policy == "la2cv":\n'
        '                                cut = max(n, min(agreed, cv))\n'
        '                            elif args.policy == "holdk":\n'
        '                                cut = max(n, len(draft) - int(round(th_)))\n'
        '                            elif args.policy in ("gate_sup", "gate_joint"):\n'
        '                                svg_ = sv0\n'
        '                                if args.policy == "gate_joint":\n'
        '                                    c0_ = n\n'
        '                                    while c0_ < len(draft) and c0_ < len(lp0) and lp0[c0_] > LHALF:\n'
        '                                        c0_ += 1\n'
        '                                    cs_ = n\n'
        '                                    while cs_ < len(ds) and cs_ < len(lps) and lps[cs_] > LHALF:\n'
        '                                        cs_ += 1\n'
        '                                    svg_ = min(sv0, c0_, cs_)\n'
        '                                cut = max(n, min(max(agreed, svg_), cv))\n'
        '                            elif args.policy == "oracle":\n'
        '                                co_, oko_ = strip_(it, reso[k].outputs[0].text)\n'
        '                                st["heal_fail"] += int(not oko_)\n'
        '                                sepo_ = "" if zh or not it["committed"] or co_[:1].isspace() or co_[:1] in ",.;:!?)" else " "\n'
        '                                do_ = units(join(it["committed"], zh) + sepo_ + co_, zh)\n'
        '                                rec["oracle"] = lcp(draft, do_) - n\n'
        '                                cut = max(n, lcp(draft, do_))\n'
        '                            st["policy_reads"] += 1\n', s)
s = rep('                it["prev"] = draft\n                it["prev_full_cands"]',
        '                it["prev2"] = it["prev"]                           # change 69: la3\n'
        '                it["prev"] = draft\n                it["prev_full_cands"]', s)
s = rep('        if args.assign:\n            raise SystemExit("hsc22: --assign is not supported")\n',
        '            ok_ = []\n'
        '            if args.policy == "oracle":                              # change 69: same prefix, whole audio\n'
        '                for k, it in enumerate(live):\n'
        '                    if it["t"] < it["dur_ms"]:\n'
        '                        prompts.append({"prompt": P0[k], "multi_modal_data": {"audio": (it["audio"][: it["dur_ms"] * 16], 16000)}})\n'
        '                        ok_.append(k)\n'
        '                        owners.append(it)\n'
        '        if args.assign:\n            raise SystemExit("hsc22: --assign is not supported")\n', s)
s = rep('            sps += [params] * len(tk)\n',
        '            sps += [params] * len(tk)\n            sps += [pp(live[k_]) for k_ in ok_]\n', s)
s = rep('            assert len(lrq) == len(prompts) == len(sps), (len(lrq), len(prompts), len(sps))\n',
        '            lrq = lrq + [dq(live[k_]) for k_ in ok_]\n'
        '            assert len(lrq) == len(prompts) == len(sps), (len(lrq), len(prompts), len(sps))\n', s)
s = rep('            rest = {k: results[o_ + j] for j, k in enumerate(tk)}; o_ += len(tk)\n',
        '            rest = {k: results[o_ + j] for j, k in enumerate(tk)}; o_ += len(tk)\n'
        '            reso = {k: results[o_ + j] for j, k in enumerate(ok_)}; o_ += len(ok_)\n', s)
s = rep('    st.update(round_s=RT, round_n=RTN, hsc30=dict(taf=args.taf, taf_shadow=args.taf_shadow, taf_temp=args.taf_temp, ctx=args.ctx))\n',
        '    st.update(round_s=RT, round_n=RTN, hsc30=dict(taf=args.taf, taf_shadow=args.taf_shadow, taf_temp=args.taf_temp, ctx=args.ctx))\n'
        '    st.update(hsc31=dict(policy=args.policy, mask_cert=args.mask_cert, const_rel=args.const_rel))\n', s)
with open(dst, "x", encoding="utf-8") as fh:
    fh.write(s)
print("wrote", dst, len(s.splitlines()), "lines")
