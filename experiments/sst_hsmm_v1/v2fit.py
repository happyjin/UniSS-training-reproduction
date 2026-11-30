"""change 69-A/B/F (ICLR v2): survival-posterior models on the h1 rollouts (LA-2+CV on open UniST), one script.
  build  walk the h1 rollouts once (hsmm_anchor.walk semantics + utterance id, read time, commit read, counterfactual labels from
         cf_decode outputs if --cf is given) -> pickle.            v2fit build --cf '<glob of cf_*.jsonl>' --out <cache.pkl>
  audit  logged vs counterfactual label disagreement (69-A)  ->  v2fit audit --cache <pkl> --out <json>
  fit    one model, one setting:  v2fit fit --cache <pkl> --kind hsmm|lr|mlp|gru [--labels log|cf] [--lik-w 1] [--beta 1]
         [--const-haz] [--mask a,v,sq,qN] [--const-rel] [--frac 1.0] [--no-final] --out-dir <dir>
         -> <dir>/heldout.json (80/20 split sha1(id) % 5 == 0 held out; metrics of the 80% model on the held-out labelled
         position-reads: ECE (10 equal-width bins), NLL, Brier, AUC, mean p / y, low-p survival by #reads, reliability bins,
         utterance-cluster bootstrap 95% CIs (1000)), <dir>/pred.npz (held-out p, y, ids, ages), <dir>/params.json (fit on
         all sequences; HSMM in hsmm_joint format, others survmodels format with the h14 dirs for loading).
HSMM = hsmm_anchor.fit (anchored, beta 1, Adam 1e-2, 4096, 60 epochs, seed 20261125, LMAX 16) with --lik-w (0 = discriminative
only) and --const-haz (hazard networks see zero inputs; exported with w1 = 0). Supervised: Adam, seed 20261125, BCE on the
labelled position-reads (train: the first 16 observations of a sequence, as the HSMM); lr / mlp 30 epochs lr 1e-2 batch 4096,
gru 30 epochs lr 3e-3 batch 512 sequences. Refuses to overwrite."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.sst_hsmm_v1 import hsmm_commit2 as H2  # noqa: E402
from experiments.sst_hsmm_v1 import hsmm_joint as HJ  # noqa: E402
from experiments.sst_hsmm_v1 import survmodels as SM  # noqa: E402
from experiments.sst_hsmm_v1.hsmm_joint import EPS, LMAX, NC, inputs_vec, relv_from_views  # noqa: E402

D0 = REPO / "eval_outputs/sst_hsmm_v1"
H14 = D0 / "h14/params.json"
held = lambda i: int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 == 0       # the change-32 split


def walk2(blocks_path, zh, relv, cf):
    from experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream import units
    seqs = []
    for line in open(blocks_path, encoding="utf-8"):
        r = json.loads(line)
        RV = relv.get(r["id"])
        if RV is None:
            continue
        fin = units(r["translation"], zh)
        n, prev, H = 0, None, {}
        for x in r["drafts"][:-1]:
            if "lp0" not in x:
                continue
            d0 = units(x["draft"], zh); d1 = units(x["draft_v1"], zh); ds = units(x["draft_sap"], zh)
            lp0 = [0.0] * n + x["lp0"]; lps = [0.0] * n + x["lps"]
            rr, vv = RV.get(x["t"], (1.0, 1.0))
            ok = H2.lcp(d0, fin)
            cft = cf.get((r["id"], x["t"])) if cf is not None else None
            okc = H2.lcp(d0, units(cft, zh)) if cft is not None else None
            c = x["cv_new"]
            for i, o in H2.observations(d0, prev, d1, ds, lp0, lps, n).items():
                h = H.setdefault(i, {"id": r["id"], "zh": zh, "i": i, "obs": [], "inps": [], "ylog": [], "ycf": [], "t": [], "commit_t": None})
                h["inps"].append(inputs_vec(rr, vv, len(h["obs"]), x["t"], zh)); h["obs"].append(o)
                lab = i >= n + c
                h["ylog"].append(int(i < ok) if lab else -1)
                h["ycf"].append(int(i < okc) if (lab and okc is not None) else -1)
                h["t"].append(x["t"])
            for i in range(n, n + c):
                if i in H:
                    h = H.pop(i); h["commit_t"] = x["t"]; seqs.append(h)
            n += c
            prev = d0
        fx = r["drafts"][-1]
        dfin = units(fx["draft"], zh)
        rr, vv = RV.get(fx["t"], (1.0, 1.0))
        for i, o in H2.final_observations(dfin, prev, n).items():
            if i in H:
                h = H[i]; h["inps"].append(inputs_vec(rr, vv, len(h["obs"]), fx["t"], zh)); h["obs"].append(o)
                h["ylog"].append(-1); h["ycf"].append(-1); h["t"].append(fx["t"])
        for h in H.values():
            h["commit_t"] = "final"
            seqs.append(h)
    return seqs


def build(a):
    if Path(a.out).exists():
        sys.exit(f"refuse to overwrite {a.out}")
    cf = None
    if a.cf:
        cf = {}
        for f in sorted(glob.glob(a.cf)):
            for r in map(json.loads, open(f, encoding="utf-8")):
                if r.get("ok", True):
                    cf[(r["id"], int(r["t"]))] = r["cf"]
        print("cf labels", len(cf), flush=True)
    E1 = D0 / "e1"
    seqs = []
    for d in ("en2zh", "zh2en"):
        relv = relv_from_views(E1 / "data" / f"items_{d}.jsonl", E1 / "views" / d)
        n0 = len(seqs)
        for f in sorted(glob.glob(str(D0 / f"h1/roll_{d}_*/blocks_{d}_w1.jsonl"))):
            seqs += walk2(f, d.endswith("zh"), relv, cf)
        print(d, "sequences", len(seqs) - n0, flush=True)
    with open(a.out, "xb") as fh:
        pickle.dump({"seqs": seqs, "has_cf": cf is not None}, fh)


def audit(a):
    if Path(a.out).exists():
        sys.exit(f"refuse to overwrite {a.out}")
    S = pickle.load(open(a.cache, "rb"))
    assert S["has_cf"]
    from collections import defaultdict
    C = defaultdict(lambda: [0, 0, 0, 0, 0])        # n, disagree, log1_cf0, log0_cf1, cf missing
    for h in S["seqs"]:
        d = "en2zh" if h["zh"] else "zh2en"
        for j, (yl, yc, t) in enumerate(zip(h["ylog"], h["ycf"], h["t"])):
            if yl < 0:
                continue
            later = "final" if h["commit_t"] == "final" else ("later" if h["commit_t"] is not None and h["commit_t"] > t else "other")
            age = str(min(j, 4))
            for key in (f"{d}/all", f"{d}/commit_{later}", f"{d}/age_{age}", "all"):
                c = C[key]
                if yc < 0:
                    c[4] += 1; continue
                c[0] += 1; c[1] += int(yl != yc); c[2] += int(yl == 1 and yc == 0); c[3] += int(yl == 0 and yc == 1)
    out = {k: {"n": v[0], "disagree": round(v[1] / max(v[0], 1), 4), "log1_cf0": round(v[2] / max(v[0], 1), 4),
               "log0_cf1": round(v[3] / max(v[0], 1), 4), "cf_missing": v[4]} for k, v in sorted(C.items())}
    for k, v in out.items():
        print(k, v, flush=True)
    json.dump(out, open(a.out, "x"), indent=1)


# ------------------------------------------------------------------------------------------------------------------ models
def transform(seqs, mask, const_rel):
    if not mask and not const_rel:
        return seqs
    out = []
    for h in seqs:
        h = dict(h)
        if mask:
            h["obs"] = [tuple(H2.NA[k] if k in mask else o[j] for j, k in enumerate(H2.KEYS)) for o in h["obs"]]
        if const_rel:
            h["inps"] = [[1.0, 1.0] + list(u[2:]) for u in h["inps"]]
        out.append(h)
    return out


def fit_hsmm(seqs, ykey, lik_w=1.0, beta=1.0, const_haz=False, epochs=60, bs=4096, lr=1e-2, seed=20261125):
    """= hsmm_anchor.fit with a likelihood weight and an optional constant hazard"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(seed)
    B = len(seqs)
    L = min(LMAX, max(len(s["obs"]) for s in seqs))
    O = torch.zeros(B, L, 4, dtype=torch.long); U = torch.zeros(B, L, 5); M = torch.zeros(B, L); T = torch.zeros(B, dtype=torch.long)
    Y = torch.full((B, L), -1, dtype=torch.long)
    for b, s in enumerate(seqs):
        k = min(len(s["obs"]), L)
        O[b, :k] = torch.tensor(s["obs"][:k]); U[b, :k] = torch.tensor(s["inps"][:k], dtype=torch.float32); M[b, :k] = 1; T[b] = k
        Y[b, :k] = torch.tensor(s[ykey][:k])
    NA = torch.tensor([H2.NA[k] for k in H2.KEYS])
    NAm = (O == NA) | (M[..., None] == 0)
    Oc = torch.where(NAm, torch.zeros_like(O), O)
    hz = 0.0 if const_haz else 1.0

    def mlp():
        return nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.g0, self.g = mlp(), mlp()
            self.E = nn.ParameterDict({f"{k}_{st}": nn.Parameter(torch.zeros(NC[k], 4)) for k in ("v", "sq") for st in ("U", "S")})
            self.E["a_U"] = nn.Parameter(torch.zeros(NC["a"], 4))
            self.E["qN_U"] = nn.Parameter(torch.zeros(NC["qN"], 2)); self.E["qN_S"] = nn.Parameter(torch.zeros(NC["qN"], 2))

        def forward(self, o, oc, na, u, t):
            r = u[..., 0]; zf = u[..., 4]
            feat = torch.stack([torch.ones_like(r), r, r * r, zf], -1)
            featq = torch.stack([torch.ones_like(r), zf], -1)

            def lp(key, j):
                if key == "qN":
                    return lambda st: torch.gather(F.log_softmax(featq @ self.E[f"qN_{st}"].T, -1), -1, oc[..., j:j + 1])[..., 0]
                return lambda st: torch.gather(F.log_softmax(feat @ self.E[f"{key}_{st}"].T, -1), -1, oc[..., j:j + 1])[..., 0]
            rest = {}
            for st in ("U", "S"):
                tot = 0.0
                for j, key in ((1, "v"), (2, "sq"), (3, "qN")):
                    tot = tot + torch.where(na[..., j], torch.zeros_like(r), lp(key, j)(st))
                rest[st] = tot
            aU = torch.where(na[..., 0], torch.zeros_like(r), lp("a", 0)("U"))
            aS = torch.where(na[..., 0], torch.zeros_like(r),
                             torch.where(oc[..., 0] == 1, torch.full_like(r, math.log(1 - EPS)), torch.full_like(r, math.log(EPS))))
            z0 = self.g0(hz * u[:, 0])[..., 0]
            zh = self.g(hz * u)[..., 0]
            lh, l1mh = F.logsigmoid(zh), F.logsigmoid(-zh)
            Lb = o.shape[1]
            valid = torch.arange(Lb)[None, :] < t[:, None]
            l1mh = torch.where(valid, l1mh, torch.zeros_like(l1mh))
            l1mh_ = l1mh.clone(); l1mh_[:, 0] = 0.0
            c1mh = torch.cumsum(l1mh_, 1)
            prior = torch.empty_like(zh)
            prior[:, 0] = F.logsigmoid(z0)
            prior[:, 1:] = F.logsigmoid(-z0)[:, None] + c1mh[:, :-1] + lh[:, 1:]
            zU = torch.cumsum(rest["U"] + aU, 1); cU = torch.cat([torch.zeros_like(zU[:, :1]), zU], 1)
            zS = torch.cumsum(rest["S"], 1); cRS = torch.cat([torch.zeros_like(zS[:, :1]), zS], 1)
            zA = torch.cumsum(aS, 1); cAS = torch.cat([torch.zeros_like(zA[:, :1]), zA], 1)
            totRS, totAS = cRS[:, -1:], cAS[:, -1:]
            w = prior + cU[:, :-1] + rest["S"] + aU + (totRS - cRS[:, 1:]) + (totAS - cAS[:, 1:])
            w = torch.where(valid, w, torch.full_like(w, -1e30))
            cens = F.logsigmoid(-z0) + torch.gather(c1mh, 1, (t - 1)[:, None])[:, 0] + torch.gather(cU, 1, t[:, None])[:, 0]
            ll = torch.logsumexp(torch.cat([w, cens[:, None]], 1), 1)
            a1 = prior + cU[:, :-1] + rest["S"] + aU - cRS[:, 1:] - cAS[:, 1:]
            num = torch.logcumsumexp(a1, 1) + cRS[:, 1:] + cAS[:, 1:]
            cen = F.logsigmoid(-z0)[:, None] + c1mh + cU[:, 1:]
            den = torch.logaddexp(num, cen)
            return ll, num - den, cen - den

    m = Model()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(B)
        tl = tb = 0.0; nb = 0
        for s in range(0, B, bs):
            idx = perm[s: s + bs]
            ll, lS, lU = m(O[idx], Oc[idx], NAm[idx], U[idx], T[idx])
            y = Y[idx]; msk = y >= 0
            bce = torch.where(msk, torch.where(y == 1, lS, lU), torch.zeros_like(lS)).sum(1)
            loss = -(lik_w * ll + beta * bce).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(ll.sum()); tb += float(bce.sum()); nb += int(msk.sum())
        hist.append({"loglik": tl / B, "bce_per_inst": -tb / max(nb, 1)})
        if ep % 10 == 9 or ep == epochs - 1:
            print(f"  epoch {ep} mean loglik {tl / B:.4f} survival BCE {-tb / max(nb, 1):.4f}", flush=True)
    sd = {k: v.detach().numpy() for k, v in m.state_dict().items()}
    w10 = sd["g0.0.weight"] * hz; w1 = sd["g.0.weight"] * hz
    params = {"g0": {"w1": w10.tolist(), "b1": sd["g0.0.bias"].tolist(), "w2": sd["g0.2.weight"][0].tolist(), "b2": float(sd["g0.2.bias"][0])},
              "g": {"w1": w1.tolist(), "b1": sd["g.0.bias"].tolist(), "w2": sd["g.2.weight"][0].tolist(), "b2": float(sd["g.2.bias"][0])},
              "E": {k.split(".", 1)[1]: v.tolist() for k, v in sd.items() if k.startswith("E.")}}
    with torch.no_grad():
        P = HJ.NParams(params)
        k = min(30, B)
        _, lS, _ = m(O[:k], Oc[:k], NAm[:k], U[:k], T[:k])
        dmax = 0.0
        for b in range(k):
            s = seqs[b]
            for j in range(min(len(s["obs"]), L)):
                dmax = max(dmax, abs(math.exp(float(lS[b, j])) - HJ.posterior_stable(s["obs"][:j + 1], s["inps"][:j + 1], P)))
    return {"kind": "hsmm", "params": params}, hist, dmax


def instances(seqs, ykey, maxlen=None):
    """labelled (seq index, step) pairs, steps < maxlen if given"""
    out = []
    for b, s in enumerate(seqs):
        for j, y in enumerate(s[ykey]):
            if y >= 0 and (maxlen is None or j < maxlen):
                out.append((b, j, y))
    return out


def fit_sup(seqs, ykey, kind, seed=20261125):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(seed); np.random.seed(seed)
    if kind in ("lr", "mlp"):
        ins = instances(seqs, ykey, LMAX)
        X = torch.tensor(np.stack([SM.feats(kind, seqs[b]["obs"], seqs[b]["inps"], j) for b, j, _ in ins]), dtype=torch.float32)
        Yt = torch.tensor([y for _, _, y in ins], dtype=torch.float32)
        net = nn.Linear(X.shape[1], 1) if kind == "lr" else nn.Sequential(nn.Linear(X.shape[1], 32), nn.Tanh(), nn.Linear(32, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        hist = []
        for ep in range(30):
            perm = torch.randperm(len(X)); tl = 0.0
            for s in range(0, len(X), 4096):
                idx = perm[s: s + 4096]
                loss = F.binary_cross_entropy_with_logits(net(X[idx])[:, 0], Yt[idx])
                opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss) * len(idx)
            hist.append(tl / len(X))
        sd = {k: v.detach().numpy() for k, v in net.state_dict().items()}
        if kind == "lr":
            model = {"w": sd["weight"][0].tolist(), "b": float(sd["bias"][0])}
        else:
            model = {"w1": sd["0.weight"].tolist(), "b1": sd["0.bias"].tolist(), "w2": sd["2.weight"][0].tolist(), "b2": float(sd["2.bias"][0])}
        return {"kind": kind, "model": model}, hist
    assert kind == "gru"
    B = len(seqs); L = min(LMAX, max(len(s["obs"]) for s in seqs))
    X = torch.zeros(B, L, SM.NOBS + 5); Y = torch.full((B, L), -1.0)
    for b, s in enumerate(seqs):
        for j in range(min(len(s["obs"]), L)):
            X[b, j] = torch.tensor(np.concatenate([SM.onehot(s["obs"][j]), np.asarray(s["inps"][j], float)]), dtype=torch.float32)
            Y[b, j] = float(s[ykey][j])
    keep = (Y >= 0).any(1)
    X, Y = X[keep], Y[keep]
    gru = nn.GRU(SM.NOBS + 5, 32, batch_first=True); out = nn.Linear(32, 1)
    opt = torch.optim.Adam(list(gru.parameters()) + list(out.parameters()), lr=3e-3)
    hist = []
    for ep in range(30):
        perm = torch.randperm(len(X)); tl = 0.0; tn = 0
        for s in range(0, len(X), 512):
            idx = perm[s: s + 512]
            h, _ = gru(X[idx]); z = out(h)[..., 0]; y = Y[idx]; m = y >= 0
            loss = F.binary_cross_entropy_with_logits(z[m], y[m])
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss) * int(m.sum()); tn += int(m.sum())
        hist.append(tl / tn)
    sd = {k: v.detach().numpy() for k, v in gru.state_dict().items()}
    so = {k: v.detach().numpy() for k, v in out.state_dict().items()}
    model = {"wih": sd["weight_ih_l0"].tolist(), "whh": sd["weight_hh_l0"].tolist(), "bih": sd["bias_ih_l0"].tolist(),
             "bhh": sd["bias_hh_l0"].tolist(), "wo": so["weight"][0].tolist(), "bo": float(so["bias"][0])}
    return {"kind": "gru", "model": model}, hist


def predictor(res):
    if res["kind"] == "hsmm":
        P = HJ.NParams(res["params"])
        return lambda o, u: HJ.posterior_stable(o, u, P)
    m = SM.load(res)
    return lambda o, u: SM.posterior(m, o, u)


def metrics(p, y, ids, ages, nboot=1000, seed=20261125):
    from experiments.sst_hsmm_v1.hsmm_dep import ece
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); y = np.asarray(y, float); ages = np.minimum(np.asarray(ages), 4)

    def core(pp, yy):
        return {"ece": ece(pp, yy), "nll": float(-(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)).mean()),
                "brier": float(((pp - yy) ** 2).mean()), "auc": H2.auc(yy, pp)}
    out = core(p, y)
    out.update(mean_p=float(p.mean()), mean_y=float(y.mean()), n=int(len(p)))
    out["low_p_survival_by_reads"] = {int(k): (float(y[(ages == k) & (p < 0.1)].mean()) if ((ages == k) & (p < 0.1)).any() else None,
                                            int(((ages == k) & (p < 0.1)).sum())) for k in (1, 2, 3, 4)}
    bins = np.linspace(0, 1, 11)
    out["reliability"] = [(float(bins[k]), float(p[(p >= bins[k]) & (p < bins[k + 1] + (k == 9))].mean()) if ((p >= bins[k]) & (p < bins[k + 1] + (k == 9))).any() else None,
                           float(y[(p >= bins[k]) & (p < bins[k + 1] + (k == 9))].mean()) if ((p >= bins[k]) & (p < bins[k + 1] + (k == 9))).any() else None,
                           int(((p >= bins[k]) & (p < bins[k + 1] + (k == 9))).sum())) for k in range(10)]
    near = (p >= 0.6) & (p < 0.9)
    out["survival_p_0.6_0.9"] = [float(y[near].mean()) if near.any() else None, float(p[near].mean()) if near.any() else None, int(near.sum())]
    uid = sorted(set(ids)); pos = {u: k for k, u in enumerate(uid)}
    gi = np.array([pos[i] for i in ids]); groups = [np.where(gi == k)[0] for k in range(len(uid))]
    rng = np.random.default_rng(seed); bs = {k: [] for k in ("ece", "nll", "brier", "auc")}
    for _ in range(nboot):
        sel = np.concatenate([groups[k] for k in rng.integers(0, len(uid), len(uid))])
        c = core(p[sel], y[sel])
        for k in bs:
            bs[k].append(c[k])
    out["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
    out["n_utterances"] = len(uid)
    return out


def fit(a):
    od = Path(a.out_dir)
    if od.exists():
        sys.exit(f"refuse to overwrite {od}")
    S = pickle.load(open(a.cache, "rb"))
    ykey = "ycf" if a.labels == "cf" else "ylog"
    assert ykey == "ylog" or S["has_cf"]
    mask = set(x for x in a.mask.split(",") if x)
    seqs = transform(S["seqs"], mask, a.const_rel)
    train = [s for s in seqs if not held(s["id"])]
    if a.frac < 1.0:
        train = [s for s in train if int(hashlib.sha1((s["id"] + "|frac").encode()).hexdigest(), 16) % 10000 < a.frac * 10000]
    test = [s for s in seqs if held(s["id"])]
    print("train sequences", len(train), "held-out sequences", len(test), flush=True)

    def one(tr):
        if a.kind == "hsmm":
            return fit_hsmm(tr, ykey, lik_w=a.lik_w, beta=a.beta, const_haz=a.const_haz)
        res, hist = fit_sup(tr, ykey, a.kind)
        return res, hist, None
    res80, hist80, chk = one(train)
    pr = predictor(res80)
    p, y, ids, ages = [], [], [], []
    for s in test:
        for j, yy in enumerate(s[ykey]):
            if yy >= 0:
                p.append(pr(s["obs"][: j + 1], s["inps"][: j + 1])); y.append(yy); ids.append(s["id"]); ages.append(j + 1)
    met = metrics(p, y, ids, ages)
    met.update(config=vars(a), filter_check=chk, n_train_seq=len(train), hist_last=hist80[-1] if hist80 else None)
    od.mkdir(parents=True)
    json.dump(met, open(od / "heldout.json", "x"), indent=1)
    np.savez(od / "pred.npz", p=np.asarray(p), y=np.asarray(y), ids=np.asarray(ids), ages=np.asarray(ages))
    print("heldout", json.dumps({k: met[k] for k in ("ece", "nll", "brier", "auc", "mean_p", "mean_y", "n", "ci95")}), flush=True)
    if a.no_final:
        return
    resall, histall, chk2 = one(seqs)
    dirs = json.load(open(H14))["dirs"]
    if resall["kind"] == "hsmm":
        out = {"lmax": LMAX, "eps": EPS, "joint": True, "anchored": a.beta > 0, "beta": a.beta, "lik_w": a.lik_w, "const_haz": a.const_haz,
               "mask": sorted(mask), "const_rel": a.const_rel, "labels": a.labels, "params": resall["params"], "filter_check": chk2,
               "dirs": {d: {"params": resall["params"]} for d in ("en2zh", "zh2en")}}
    else:
        out = {"kind": resall["kind"], "model": resall["model"], "labels": a.labels, "mask": sorted(mask), "const_rel": a.const_rel, "dirs": dirs}
    json.dump(out, open(od / "params.json", "x"))
    print("final fit written", od / "params.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "audit", "fit"))
    ap.add_argument("--cf", default="")
    ap.add_argument("--cache", default=str(D0 / "v2fit/seqs.pkl"))
    ap.add_argument("--out", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--kind", default="hsmm", choices=("hsmm", "lr", "mlp", "gru"))
    ap.add_argument("--labels", default="log", choices=("log", "cf"))
    ap.add_argument("--lik-w", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--const-haz", action="store_true")
    ap.add_argument("--mask", default="")
    ap.add_argument("--const-rel", action="store_true")
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--no-final", action="store_true")
    a = ap.parse_args()
    {"build": build, "audit": audit, "fit": fit}[a.mode](a)


if __name__ == "__main__":
    main()
