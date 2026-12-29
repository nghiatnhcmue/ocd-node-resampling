# Gói thực nghiệm bổ sung Q2 (kế hoạch: results/explore/PLAN_Q2.md)
#   A  ablation  tách BH và tỉ phần cạnh tranh; ngưỡng hiệu chỉnh 5 phần như NR (fresh3, ego_tw)
#   B  (trong A) mức giữ nguyên phủ, bậc và điểm trên các đỉnh không bị rút lại
#   C  r_sens    độ nhạy theo tỉ lệ rút lại r (fresh2, replicate 1)
#   D  ppi       mạng protein có trọng số (BM3) và BioGRID (dữ liệu phát triển, không trọng số)
#   E  topo      kiểm định kết hợp số cạnh và trọng số (NR-Joint); kiểm tra trước trên tune2
#   F  timing    phân rã thời gian của NR; chạy song song thật
#   python3 -m experiments.q2_supplement --phase <pha> [--dry-run] [--workers 5]
#   python3 -m experiments.q2_supplement --phase report   ghi results/paper/q2_supplement.json, results/explore/Q2_SUPPLEMENT.md
from __future__ import annotations

import settings as S  # phải nạp trước numpy: settings đặt OMP/OPENBLAS/MKL_NUM_THREADS = 1

import argparse
import csv
import json
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bench import datasets, jobs, stats
from experiments import (explore_calib as CAL, explore_final as FN, explore_fold as FO, explore_layer as L,
                         explore_pnull as PN, explore_post as P, explore_refine as RF)
from experiments.idle_timing import TWITTER_NETS

OUT = S.RESULTS / "explore" / "q2"
SUMMARY = S.RESULTS / "paper" / "q2_supplement.json"
REPORT = S.RESULTS / "explore" / "Q2_SUPPLEMENT.md"
MAIN = FN.MAIN
ALPHA = FN.ALPHA
FLOOR = CAL.T_MIN
TIME_LIMIT = 21600
INF = float("inf")
EPS = 1e-12
MAX_RATE = 700.0

# điểm có ngưỡng hiệu chỉnh bằng 5 phần rút lại; C là NR của bài, PRAW_C là RAWP
FOLD_KEYS = ("C", "PRAW_C", "BH_ONLY", "COMP_ONLY", "JOINT", "JOINT_MEAN", "JOINT_UNW")
RULE_OF = {"C": "NR", "PRAW_C": "RAWP", "BH_ONLY": "NR_BH", "COMP_ONLY": "NR_COMP", "JOINT": "NR_JOINT",
           "JOINT_MEAN": "NR_JMEAN", "JOINT_UNW": "NR_JUNW"}
KEY_OF = {**{v: k for k, v in RULE_OF.items()}, "FT13": "C", "FT05": "C", "FN": "C"}
NAME = {"base": "Base", "NR": "NR-Full", "RAWP": "RAWP", "NR_BH": "NR-BH", "NR_COMP": "NR-COMP", "FT13": "FT-1.3",
        "FT05": "FT-0.5", "FN": "FN-Full", "NR_JOINT": "NR-Joint", "NR_JMEAN": "NR-Joint-gm", "NR_JUNW": "NR-Joint-uw",
        "FRAC": "FRAC", "FIT": "FIT", "CAS": "CAS", "CAS_ADD": "CAS+", "OSLOM_R": "OSLOM-R", "R_D": "OSLOM-R+NR"}
# quy tắc so với E34 khi dùng lại phủ gốc đã lưu (của tôi, của E34)
REPRO = (("NR", "D"), ("RAWP", "PRAW_D"), ("FT13", "Q05"), ("FN", "C"), ("FT05", "E"))


def clock():
    return jobs.clock()


# ---------------------------------------------------------------- điểm
def degree_pvalues(model, cores, E, member):
    # p_d(u, C) = P{Poisson(Λ_d) >= T_d}, T_d = |N(u) ∩ C|, Λ_d = Σ_{v ∈ C} -ln(1 - p_uv), p_uv = min(1, d_u d_v / D);
    # -ln(1 - p) lấy 700 khi p = 1; cộng 1e-12 như cpoisson. Chỉ tính ở ô u ∉ C có ít nhất một cạnh vào C.
    from scipy.stats import poisson
    d, D = model.d, model.dT
    Pd = np.ones(E.shape)
    for c, core in enumerate(cores):
        js = np.array(sorted(model.idx[v] for v in core), dtype=int)
        js = js[d[js] > 0]
        rows = np.nonzero((E[:, c] > 0) & ~member[:, c])[0]
        if not len(rows) or not len(js):
            continue
        p = np.minimum(1.0, d[rows][:, None] * d[js][None, :] / D)
        lam = np.full(p.shape, MAX_RATE)
        soft = p < 1.0
        lam[soft] = -np.log1p(-p[soft])
        Pd[rows, c] = np.minimum(1.0, poisson.sf(E[rows, c] - 1, lam.sum(1)) + EPS)
    return Pd


def unit_weights(g):
    import networkx as nx
    h = nx.Graph()
    h.add_nodes_from(g)
    h.add_edges_from((u, v, {"weight": 1.0}) for u, v in g.edges())
    return h


# như explore_post.all_scores (cùng mã cho C, PRAW_C, FRAC_C, LFM) cộng các biến thể; tm cộng dồn thời gian từng bước
def ext_scores(g, cover, tm=None, extras=True):
    from dotccm import competitive, cpoisson
    from dotccm.ccm import CCM
    tm = Counter() if tm is None else tm
    n = g.number_of_nodes()
    keep = [j for j, c in enumerate(cover) if 2 <= len(c) <= n / 2]
    if not keep:
        return None
    kept = [set(cover[j]) for j in keep]
    t0 = clock()
    model = CCM(g)
    law = cpoisson.make_law(g, model, "gamma")
    t1 = clock()
    Pw, T, E, _ = cpoisson.node_core_pvalues(g, kept, model, "cpoisson", law)
    t2 = clock()
    member, share = competitive.shares(g, model, kept)
    t3 = clock()
    Pbh = competitive.bh_adjusted(Pw, member)
    t4 = clock()
    tm["ccm"] += t1 - t0
    tm["panjer"] += t2 - t1
    tm["em"] += t3 - t2
    tm["bh"] += t4 - t3
    off = lambda x: np.where(member, -np.inf, x)
    out = {"keep": keep, "nodes": [int(u) for u in model.nodes], "n": n}
    out["C"] = off(competitive.scores(Pbh, share))
    if not extras:
        return out
    floor = competitive.P_FLOOR
    out["PRAW_C"] = off(-np.log10(np.maximum(Pw, floor)))
    out["BH_ONLY"] = off(-np.log10(np.maximum(Pbh, floor)))
    out["COMP_ONLY"] = off(competitive.scores(Pw, share))
    t0 = clock()
    Pd = degree_pvalues(model, kept, E, member)
    Pj = np.maximum(Pw, Pd)
    Pjbh = competitive.bh_adjusted(Pj, member)
    out["JOINT"] = off(competitive.scores(Pjbh, share))
    out["JOINT_MEAN"] = off(competitive.scores(competitive.bh_adjusted(np.sqrt(Pw * Pd), member), share))
    _, share_u = competitive.shares(unit_weights(g), model, kept)
    out["JOINT_UNW"] = off(competitive.scores(Pjbh, share_u))
    s = model.s[:, None]
    out["FRAC_C"] = off(np.divide(T, s, out=np.zeros_like(T), where=s > 0))
    M = member.astype(float)
    kin, vol = (T * M).sum(0), (s * M).sum(0)
    gain = ((kin[None, :] + 2 * T) * vol[None, :] > kin[None, :] * (vol[None, :] + s)) & (T > 0)
    out["LFM"] = off(np.where(gain, 1.0, -np.inf))
    tm["joint"] += clock() - t0
    return out


# chỉ điểm C (NR) ở các hàng trong mask: cùng công thức, bỏ các ô không dùng (ô thành viên, hàng ngoài mask) cho nhanh
def c_scores_rows(g, cover, mask):
    from dotccm import competitive, cpoisson
    from dotccm.ccm import CCM
    n = g.number_of_nodes()
    keep = [j for j, c in enumerate(cover) if 2 <= len(c) <= n / 2]
    if not keep:
        return None
    kept = [set(cover[j]) for j in keep]
    model = CCM(g)
    law = cpoisson.make_law(g, model, "gamma")
    T, _, member = cpoisson.pair_stats(g, kept, model)
    core_idx = [np.array(sorted(model.idx[v] for v in c), dtype=int) for c in kept]
    rows, cols = np.nonzero((T > 0) & mask[:, None] & ~member)
    ok = (model.s[rows] > 0) & (model.sT > 0)
    rows, cols = rows[ok], cols[ok]
    Pw = np.ones(T.shape)
    params = [cpoisson._pair_params(model, iu, core_idx[c]) for iu, c in zip(rows, cols)]
    if len(rows):
        Pw[rows, cols] = cpoisson.cp_tails(T[rows, cols], [a for a, _ in params], [b for _, b in params], law, 400)
    share = shares_rows(g, model, kept, mask)
    idx = np.nonzero(mask)[0]
    sub = competitive.scores(competitive.bh_adjusted(Pw[idx], member[idx]), share[idx])
    out = np.full((n, len(keep)), -np.inf)
    out[idx] = np.where(member[idx], -np.inf, sub)
    return {"keep": keep, "nodes": [int(u) for u in model.nodes], "C": out}


# competitive.shares chỉ cho các đỉnh trong mask (EM theo từng đỉnh nên các hàng khác không ảnh hưởng)
def shares_rows(graph, model, cover, mask):
    from dotccm import competitive
    member = competitive.membership(model, cover)
    d = model.d
    vol = member.T.astype(float) @ d
    adj = {}
    for u, v, w in graph.edges(data="weight"):
        i, j = model.idx[u], model.idx[v]
        if i != j:
            if mask[i]:
                adj.setdefault(i, []).append((j, float(w)))
            if mask[j]:
                adj.setdefault(j, []).append((i, float(w)))
    PI = np.zeros(member.shape)
    for u, nbrs in adj.items():
        js = np.array([j for j, _ in nbrs])
        w = np.array([x for _, x in nbrs])
        w = w / w.mean()
        cs = np.nonzero(member[js].any(0) | member[u])[0]
        if not len(cs):
            continue
        den = np.maximum(vol[cs] - np.where(member[u, cs], d[u], 0.0), 1e-9)
        background = (d[js] / d.sum())[:, None]
        Q = np.hstack([background, member[js][:, cs] * d[js][:, None] / den])
        PI[u, cs] = competitive._em(Q, w)[1:]
    return PI / np.maximum(PI.max(1, keepdims=True), 1e-12)


def adds_of(sc, key, t):
    if sc is None or not np.isfinite(t):
        return []
    return [[sc["nodes"][i], sc["keep"][j]] for i, j in zip(*np.nonzero(sc[key] >= t))]


def pick(x, floor=FLOOR, alpha=ALPHA):
    x = np.asarray(x, dtype=float)
    if not x.size:
        return INF
    for c in sorted({floor} | {float(v) for v in x if np.isfinite(v) and v > floor}):
        if float((x >= c).mean()) <= alpha:
            return c
    return INF


def fin(x):
    return float(x) if x is not None and np.isfinite(x) else None


def unfin(x):
    return INF if x is None else float(x)


def med_iqr(xs):
    xs = sorted(float(x) for x in xs if x is not None and np.isfinite(x))
    if not xs:
        return None
    q = statistics.quantiles(xs, n=4, method="inclusive") if len(xs) >= 2 else [xs[0], xs[0], xs[0]]
    return {"median": statistics.median(xs), "q1": q[0], "q3": q[2], "n": len(xs)}


# ---------------------------------------------------------------- B: mức giữ nguyên trên V \ F
def onmi(graph, pred, true):
    from bench import metrics
    from cdlib import evaluation
    if not pred or not true:
        return None
    try:
        r = evaluation.overlapping_normalized_mutual_information_MGH(metrics._clustering(graph, true),
                                                                     metrics._clustering(graph, pred))
        return float(getattr(r, "score", r))
    except Exception:
        return None


def restrict(cover, keepn, m=2):
    return [c & keepn for c in cover if len(c & keepn) >= m]


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 0.0


def preservation(g, h, mask, nodes, cover, fc, base, fsc, truth):
    from bench import metrics
    from scipy.stats import spearmanr
    n = len(nodes)
    keepn = {nodes[i] for i in np.nonzero(~mask)[0]}
    sub = g.subgraph(keepn)
    A, B = restrict(cover, keepn), restrict(fc, keepn)
    elig = lambda cs: sum(2 <= len(c) <= n / 2 for c in cs)
    out = {"onmi": onmi(sub, B, A),
           "f1": metrics.f1_yl([sorted(c) for c in B], [sorted(c) for c in A]) if A and B else None,
           "elig_base": elig(cover), "elig_fold": elig(fc), "elig_ratio": elig(fc) / max(1, elig(cover))}
    ks = sorted(keepn)
    dg = np.array([g.degree(u) for u in ks], dtype=float)
    dh = np.array([h.degree(u) for u in ks], dtype=float)
    sg = np.array([g.degree(u, weight="weight") for u in ks], dtype=float)
    sh = np.array([h.degree(u, weight="weight") for u in ks], dtype=float)
    out["deg_dev"] = float(dh.mean() / dg.mean() - 1) if dg.mean() > 0 else None
    out["str_dev"] = float(sh.mean() / sg.mean() - 1) if sg.mean() > 0 else None
    pos = dg > 0
    out["deg_absdev"] = float(np.mean(np.abs(dh[pos] - dg[pos]) / dg[pos])) if pos.any() else None
    pos = sg > 0
    out["str_absdev"] = float(np.mean(np.abs(sh[pos] - sg[pos]) / sg[pos])) if pos.any() else None
    if truth:
        kn = keepn & set().union(*truth)
        sl = g.subgraph(kn)
        Tr = restrict(truth, kn)
        out["onmi_truth_base"] = onmi(sl, restrict(cover, kn), Tr)
        out["onmi_truth_fold"] = onmi(sl, restrict(fc, kn), Tr)
    out.update(spearman=None, matched=0, cells=0)
    if base is not None and fsc is not None:
        colb = {j: c for c, j in enumerate(base["keep"])}
        colf = {j: c for c, j in enumerate(fsc["keep"])}
        rows = np.nonzero(~mask)[0]
        xs, ys = [], []
        for jb in base["keep"]:
            cb = set(cover[jb])
            jf = max(fsc["keep"], key=lambda j: jaccard(cb, set(fc[j])))
            if jaccard(cb, set(fc[jf])) < 0.5:
                continue
            out["matched"] += 1
            x, y = base["C"][rows, colb[jb]], fsc["C"][rows, colf[jf]]
            ok = np.isfinite(x) & np.isfinite(y) & (np.maximum(x, y) > 0)
            xs.append(x[ok])
            ys.append(y[ok])
        if xs:
            x, y = np.concatenate(xs), np.concatenate(ys)
            out["cells"] = int(x.size)
            if x.size >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
                out["spearman"] = float(spearmanr(x, y).correlation)
    return out


# ---------------------------------------------------------------- A, B, E: một lượt 5 phần rút lại, mọi biến thể điểm
ABL_SETS = ("fresh3", "ego_tw")
KINDS = ("null", "pn0.2", "pn0.5")
PRE_SET = "tune2"


def abl_nets(ds, kind):
    if kind == "net":
        return [d["net_id"] for d in datasets.list_networks(ds)]
    if ds == "ego_tw" and kind == "pn0.5":
        return sorted(random.Random("e34-pn0.5").sample([d["net_id"] for d in datasets.list_networks(ds)], 25))
    return FN.extra_nets(ds, kind)


def abl_path(kind, ds, method, net_id):
    return OUT / "abl" / kind / ds / method / ("%s.json" % net_id)


def abl_jobs(sets, kinds=("net",) + KINDS):
    out = [(k, ds, n, m) for ds in sets for k in kinds for n in abl_nets(ds, k) for m in MAIN]
    return out


def run_abl(kind, ds, net_id, method):
    S.preload_native_libs()
    t_all = clock()
    g, truth, F = FN.graph_of(kind, ds, net_id)
    ref = jobs.read_ok(FN.path(kind, ds, method, net_id))
    tb, tf = Counter(), Counter()
    err = None
    if ref:
        cover, src = [set(c) for c in ref["cover"]], "E34"
        err = ref.get("detector_error")
    else:
        t0 = clock()
        cover, err = FN.detect(method, g)
        tb["detect"] += clock() - t0
        src = "detect"
        if err and kind == "net":
            raise RuntimeError(err)
    base = ext_scores(g, cover, tb)
    nodes = sorted(g)
    n = len(nodes)
    rng = np.random.default_rng(FO.SEED)
    part = rng.permutation(n) % FO.FOLDS
    tops = {k: np.full(n, -np.inf) for k in FOLD_KEYS}
    kept, info, pres = [], [], []
    for f in range(FO.FOLDS):
        mask = part == f
        t0 = clock()
        h = FO.redraw(g, mask, rng)
        tf["redraw"] += clock() - t0
        t0 = clock()
        fc, ferr = FN.detect(method, h)
        tf["detect"] += clock() - t0
        sc = ext_scores(h, fc, tf)
        if sc is not None:
            assert sc["nodes"] == nodes
            for k in FOLD_KEYS:
                tops[k][mask] = sc[k].max(1)[mask]
        kept.append(len(sc["keep"]) if sc else 0)
        info.append({"fold": f, "nodes": int(mask.sum()), "K": len(fc), "kept": kept[-1], "detector_error": ferr})
        if kind == "net":
            pres.append(preservation(g, h, mask, nodes, cover, fc, base, sc, [set(c) for c in truth] if truth else []))
    th = {RULE_OF[k]: FN.threshold(tops[k], part, kept, FLOOR) for k in FOLD_KEYS}
    th["FT13"], th["FT05"] = FN.Q05, FLOOR
    if ref and "C" in ref["thresholds"]:
        th["FN"] = unfin(ref["thresholds"]["C"])
    adds = {r: adds_of(base, KEY_OF[r], t) for r, t in th.items()}
    rec = {"status": "ok", "kind": kind, "dataset": ds, "net_id": net_id, "method": method, "n": n, "cover_source": src,
           "cover": [sorted(c) for c in cover], "detector_error": err, "alpha": ALPHA, "floor": FLOOR,
           "kept": len(base["keep"]) if base else 0, "kept_folds": kept, "folds": info,
           "thresholds": {r: fin(t) for r, t in th.items()}, "adds": adds, "preservation": pres,
           "seconds": {"base": dict(tb), "folds": dict(tf), "total": clock() - t_all}}
    if ref:
        rec["repro"] = {mine: {"adds": sorted(map(tuple, adds[mine])) == sorted(map(tuple, ref["adds"][theirs])),
                               "threshold": (ref["thresholds"][theirs] is None and not np.isfinite(th[mine])) or
                               (ref["thresholds"][theirs] is not None and abs(ref["thresholds"][theirs] - th[mine]) <= 1e-9)}
                        for mine, theirs in REPRO if mine in th and theirs in ref["adds"]}
    if F is not None:
        rec["F_size"] = len(F)
        rec["rates"] = {r: {"F_nodes": len({u for u, _ in a if u in F}) / len(F), "F_added": sum(u in F for u, _ in a)}
                        for r, a in adds.items()}
    S.check_local_modules()
    jobs.write_json(abl_path(kind, ds, method, net_id), rec)
    print("[DONE]", kind, ds, net_id, method, " ".join("%s %s/%d" % (r, "inf" if t is None else "%.3f" % t, len(adds[r]))
                                                       for r, t in rec["thresholds"].items()), flush=True)


# ---------------------------------------------------------------- chấm (A, E)
def evaluate_cover(ds, g, cover, truth):
    from bench import metrics
    real = ds in datasets.REAL
    if not cover:
        return dict(onmi=0.0, omega=0.0, f1=0.0, onf1=0.0)
    s = metrics.evaluate(ds, g, cover, truth)
    pre = "labeled_" if real else ""
    return dict(onmi=s.get(pre + "onmi_mgh", 0.0), omega=s.get(pre + "omega", 0.0), f1=s.get(pre + "f1", 0.0),
                onf1=s.get(pre + "onf1", 0.0))


def _abl_score(job):
    import dotccm
    ds, net_id, method = job
    S.preload_native_libs()
    rec = jobs.read_ok(abl_path("net", ds, method, net_id))
    if not rec:
        return []
    g0, truth = datasets.load(ds, net_id)
    g = dotccm.canonical_graph(g0)
    tr = [set(c) for c in truth]
    cover = [set(c) for c in rec["cover"]]
    rows, seen = [], {}
    for rule in ("base",) + tuple(rec["adds"]):
        fin_cover = [set(c) for c in cover]
        for u, j in rec["adds"].get(rule, []):
            fin_cover[j].add(u)
        sig = frozenset((i, frozenset(c)) for i, c in enumerate(fin_cover))
        if sig not in seen:
            seen[sig] = evaluate_cover(ds, g, fin_cover, truth)
        row = {"dataset": ds, "method": method, "rule": rule, "net_id": net_id, **seen[sig]}
        if rule != "base":
            graded, wrong = P.false_adds(tr, cover, rec["adds"][rule]) if rec["adds"][rule] else (0, 0)
            row.update(threshold=rec["thresholds"][rule], added=len(rec["adds"][rule]), graded=graded, false_adds=wrong)
        rows.append(row)
    return rows


def write_csv(path, rows):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def abl_scores_path(ds):
    return OUT / "abl" / ("scores_%s.csv" % ds)


def abl_score(sets, workers):
    for ds in sets:
        js = [(ds, n, m) for n in abl_nets(ds, "net") for m in MAIN]
        with ProcessPoolExecutor(workers) as pool:
            rows = [r for x in pool.map(_abl_score, js, chunksize=2) for r in x]
        write_csv(abl_scores_path(ds), rows)
        print("Đã chấm %s: %d dòng" % (ds, len(rows)), flush=True)


# ---------------------------------------------------------------- C: độ nhạy theo r
RS_SET = "fresh2"
RS = (0.05, 0.10, 0.20, 0.25, 0.50)
KS = (20, 10, 5, 4, 2)
RS_RUNS = 5
RS_SEEDS = (0, 1, 2)
RS_SEED = 52000


def rs_nets(count):
    reps = [d for d in datasets.list_networks(RS_SET) if int(d["replicate"]) == 1]
    if count >= len(reps):
        return sorted(d["net_id"] for d in reps)
    by = {}
    for d in reps:
        by.setdefault((d["mu"], d["mu_w"]), []).append(d["net_id"])
    per = count // len(by)
    rnd = random.Random("q2-rsens")
    return sorted(x for k in sorted(by) for x in rnd.sample(sorted(by[k]), per))


def rs_path(kind, method, net_id, seed):
    return OUT / "rsens" / kind / method / ("%s_s%s.json" % (net_id, seed))


def fold_run(g, method, mask, rng, cover, nodes):
    t0 = clock()
    h = FO.redraw(g, mask, rng)
    t1 = clock()
    fc, err = FN.detect(method, h)
    t2 = clock()
    sc = c_scores_rows(h, fc, mask)
    t3 = clock()
    keepn = {nodes[i] for i in np.nonzero(~mask)[0]}
    return {"top": sc["C"].max(1)[mask] if sc else np.full(int(mask.sum()), -np.inf), "kept": len(sc["keep"]) if sc else 0,
            "onmi": onmi(g.subgraph(keepn), restrict(fc, keepn), restrict(cover, keepn)), "err": err,
            "seconds": {"redraw": t1 - t0, "detect": t2 - t1, "score": t3 - t2}}


def rs_summary(runs, base, F):
    x = np.concatenate([r["top"] for r in runs if r["kept"] > 0]) if any(r["kept"] > 0 for r in runs) else np.zeros(0)
    t = pick(x) if x.size else INF
    adds = adds_of(base, "C", t)
    out = {"threshold": fin(t), "R": int(x.size), "informative": sum(r["kept"] > 0 for r in runs), "runs": len(runs),
           "onmi_pres": [r["onmi"] for r in runs], "seconds": sum(sum(r["seconds"].values()) for r in runs),
           "detect_seconds": sum(r["seconds"]["detect"] for r in runs), "errors": sum(bool(r["err"]) for r in runs)}
    if F is None:
        out["adds"] = adds
    else:
        out["F_nodes"] = len({u for u, _ in adds if u in F}) / len(F)
        out["added"] = len(adds)
    return out


def run_rs(kind, net_id, method, seed):
    S.preload_native_libs()
    seed = int(seed)
    g, truth, F = FN.graph_of("net" if kind == "net" else "pn0.2", RS_SET, net_id)
    ref = jobs.read_ok(FN.path("net", RS_SET, method, net_id)) if kind == "net" else None
    if ref:
        cover = [set(c) for c in ref["cover"]]
    else:
        cover, err = FN.detect(method, g)
        if err and kind == "net":
            raise RuntimeError(err)
    base = ext_scores(g, cover, extras=False)
    nodes = sorted(g)
    n = len(nodes)
    rec = {"status": "ok", "kind": kind, "dataset": RS_SET, "net_id": net_id, "method": method, "seed": seed, "n": n,
           "cover": [sorted(c) for c in cover], "c1": {}, "c2": {}}
    for ri, r in enumerate(RS):
        rng = np.random.default_rng([RS_SEED, zlib.crc32(net_id.encode()), seed, ri])
        size = int(round(r * n))
        runs = []
        for _ in range(RS_RUNS):
            mask = np.zeros(n, dtype=bool)
            mask[rng.choice(n, size=size, replace=False)] = True
            runs.append(fold_run(g, method, mask, rng, cover, nodes))
        rec["c1"]["%g" % r] = rs_summary(runs, base, F)
    for K in KS:
        rng = np.random.default_rng(FO.SEED if seed == 0 else [FO.SEED, seed])
        part = rng.permutation(n) % K
        runs = [fold_run(g, method, part == f, rng, cover, nodes) for f in range(K)]
        rec["c2"]["%d" % K] = rs_summary(runs, base, F)
    if ref and seed == 0:
        rec["repro_D"] = {"stored": ref["thresholds"]["D"], "c2_K5": rec["c2"]["5"]["threshold"]}
    if F is not None:
        rec["F_size"] = len(F)
    S.check_local_modules()
    jobs.write_json(rs_path(kind, method, net_id, seed), rec)
    print("[DONE] rs", kind, net_id, method, seed, flush=True)


def rs_jobs(count):
    nets = rs_nets(count)
    out = [("net", n, m, s) for s in RS_SEEDS for n in nets for m in MAIN]
    return out + [("pn0.2", n, m, 0) for n in nets for m in MAIN]


def _rs_score(job):
    import dotccm
    net_id, method = job
    S.preload_native_libs()
    g0, truth = datasets.load(RS_SET, net_id)
    g = dotccm.canonical_graph(g0)
    tr = [set(c) for c in truth]
    rows, seen = [], {}
    for seed in RS_SEEDS:
        rec = jobs.read_ok(rs_path("net", method, net_id, seed))
        if not rec:
            continue
        cover = [set(c) for c in rec["cover"]]
        for proto in ("c1", "c2"):
            for key, v in rec[proto].items():
                fc = [set(c) for c in cover]
                for u, j in v["adds"]:
                    fc[j].add(u)
                sig = frozenset((i, frozenset(c)) for i, c in enumerate(fc))
                if sig not in seen:
                    seen[sig] = evaluate_cover(RS_SET, g, fc, truth)
                graded, wrong = P.false_adds(tr, cover, v["adds"]) if v["adds"] else (0, 0)
                rows.append({"net_id": net_id, "method": method, "seed": seed, "protocol": proto, "setting": key,
                             "threshold": v["threshold"], "added": len(v["adds"]), "graded": graded, "false_adds": wrong,
                             **seen[sig]})
        if seed == RS_SEEDS[0]:
            sig = frozenset((i, frozenset(c)) for i, c in enumerate(cover))
            seen.setdefault(sig, evaluate_cover(RS_SET, g, cover, truth))
            rows.append({"net_id": net_id, "method": method, "seed": seed, "protocol": "base", "setting": "-", **seen[sig]})
    return rows


def rs_score(count, workers):
    js = [(n, m) for n in rs_nets(count) for m in MAIN]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for x in pool.map(_rs_score, js) for r in x]
    write_csv(OUT / "rsens" / "scores.csv", rows)
    print("Đã chấm r_sens: %d dòng" % len(rows), flush=True)


# ---------------------------------------------------------------- D: mạng protein
PPI_SEED_NULL = 63000
PPI_RULES = ("base", "FT05", "FT13", "FN", "NR", "FRAC", "RAWP", "NR_BH", "NR_COMP", "NR_JOINT", "FIT", "CAS", "CAS_ADD",
             "OSLOM_R", "R_D")
GOLDS = ("cyc2008", "mips", "sgd")


def ppi_nets(biogrid=True):
    out = [("test3", d["net_id"]) for d in datasets.list_networks("test3")]
    return out + ([(datasets.PPI_DEV, "biogrid")] if biogrid else [])


def ppi_path(kind, ds, method, net_id, rep):
    return OUT / "ppi" / kind / ds / method / ("%s_r%s.json" % (net_id, rep))


def ppi_graph(kind, ds, net_id, rep):
    import dotccm
    g0, truth = datasets.load(ds, net_id)
    g = dotccm.canonical_graph(g0)
    if kind == "net":
        return g, [set(c) for c in truth], None
    if kind == "null":
        h = CAL.null_of(g, [PPI_SEED_NULL, zlib.crc32(net_id.encode()), int(rep)])
        return h, [], set(h)
    h, F = PN.partial_null(g, 0.2, np.random.default_rng([PN.SEED, zlib.crc32(net_id.encode()), 20, int(rep)]))
    return h, [set(c) for c in truth], F


def golds(ds, net_id):
    if ds == datasets.PPI_DEV:
        return {"cyc2008": [set(c) for c in datasets.load(ds, net_id)[1]]}
    man = json.loads((S.DATA / "kiem_tra_3" / "MANIFEST.json").read_text())
    m = next(x for x in man["mang"] if x["ten"] == net_id)
    out = {}
    for k in GOLDS:
        p = S.DATA / m["phuc_hop"][k]["tep"].split("data/kiem_tra_luan_van/", 1)[-1]
        out[k] = [set(int(x) for x in (c.get("dinh", []) if isinstance(c, dict) else c)) for c in json.loads(p.read_text())]
    return out


def run_ppi(kind, ds, net_id, method, rep):
    S.preload_native_libs()
    t_all = clock()
    g, truth, F = ppi_graph(kind, ds, net_id, rep)
    cover, err = FN.detect(method, g)
    if err and kind == "net":
        raise RuntimeError(err)
    ref = FN.refine(g, cover)
    tb, tf = Counter(), Counter()
    base = ext_scores(g, cover, tb)
    base_ref = ext_scores(g, ref, extras=False)
    nodes = sorted(g)
    n = len(nodes)
    rng = np.random.default_rng(FO.SEED)
    part = rng.permutation(n) % FO.FOLDS
    keys = FOLD_KEYS + ("FRAC_C",)
    tops = {k: np.full(n, -np.inf) for k in keys}
    tops_ref = np.full(n, -np.inf)
    kept, kept_ref, info = [], [], []
    for f in range(FO.FOLDS):
        mask = part == f
        t0 = clock()
        h = FO.redraw(g, mask, rng)
        tf["redraw"] += clock() - t0
        t0 = clock()
        fc, ferr = FN.detect(method, h)
        tf["detect"] += clock() - t0
        sc = ext_scores(h, fc, tf)
        if sc is not None:
            for k in keys:
                tops[k][mask] = sc[k].max(1)[mask]
        t0 = clock()
        rc = FN.refine(h, fc)
        tf["refine"] += clock() - t0
        sr = ext_scores(h, rc, extras=False)
        if sr is not None:
            tops_ref[mask] = sr["C"].max(1)[mask]
        kept.append(len(sc["keep"]) if sc else 0)
        kept_ref.append(len(sr["keep"]) if sr else 0)
        info.append({"fold": f, "K": len(fc), "kept": kept[-1], "kept_ref": kept_ref[-1], "detector_error": ferr})
    fl = P.floors()
    th = {RULE_OF[k]: FN.threshold(tops[k], part, kept, FLOOR) for k in FOLD_KEYS if k in ("C", "PRAW_C", "BH_ONLY", "COMP_ONLY", "JOINT")}
    th["FRAC"] = FN.threshold(tops["FRAC_C"], part, kept, fl["FRAC_C"])
    th["R_D"] = FN.threshold(tops_ref, part, kept_ref, FLOOR)
    t0 = clock()
    th["FN"] = P.calibrate(g, method)[0]["C"]
    tb["fn_calibration"] += clock() - t0
    th["FT13"], th["FT05"], th["FIT"] = FN.Q05, FLOOR, 0.5
    key = {"FRAC": "FRAC_C", "FIT": "LFM", "R_D": "C"}
    adds = {r: adds_of(base_ref if r == "R_D" else base, key.get(r, KEY_OF.get(r, "C")), t) for r, t in th.items()}
    rec = {"status": "ok", "kind": kind, "dataset": ds, "net_id": net_id, "method": method, "rep": int(rep), "n": n,
           "m": g.number_of_edges(), "cover": [sorted(c) for c in cover], "ref": [sorted(c) for c in ref],
           "detector_error": err, "kept": len(base["keep"]) if base else 0, "folds": info,
           "thresholds": {r: fin(t) for r, t in th.items()}, "adds": adds,
           "seconds": {"base": dict(tb), "folds": dict(tf), "total": clock() - t_all}}
    if F is not None:
        tau = jobs.read_ok(RF.TAU_FILE)
        fins = {"OSLOM_R": ref, "CAS": [], "CAS_ADD": []}
        if cover:
            tab = RF.nief(g, cover)
            fins["CAS"] = RF.cas(g, cover, tau["CAS"], tab)
            fins["CAS_ADD"] = [a | b for a, b in zip(cover, RF.cas(g, cover, tau["CAS_ADD"], tab))]
        rates = {r: len({u for u, _ in a if u in F}) / len(F) for r, a in adds.items()}
        rates.update({r: FN.count_up(cover, c, F) for r, c in fins.items()})
        # R_D: phủ OSLOM tinh chỉnh rồi NR, so với phủ gốc (cả hai bước), và chỉ bước NR
        fin_rd = [set(c) for c in ref]
        for u, j in adds["R_D"]:
            fin_rd[j].add(u)
        rates["R_D_total"] = FN.count_up(cover, fin_rd, F) if cover else 0.0
        rec["rates"], rec["F_size"] = rates, len(F)
    S.check_local_modules()
    jobs.write_json(ppi_path(kind, ds, method, net_id, rep), rec)
    print("[DONE] ppi", kind, ds, net_id, method, rep, flush=True)


def ppi_jobs(null_reps, pn_reps, biogrid, biogrid_nulls):
    out = []
    for ds, net in ppi_nets(biogrid):
        reps = [("net", 0)]
        if ds != datasets.PPI_DEV or biogrid_nulls:
            reps += [("null", r) for r in range(null_reps)] + [("pn0.2", r) for r in range(pn_reps)]
        out += [(k, ds, net, m, r) for k, r in reps for m in MAIN]
    return out


def _ppi_score(job):
    from bench import metrics
    ds, net_id, method = job
    S.preload_native_libs()
    rec = jobs.read_ok(ppi_path("net", ds, method, net_id, 0))
    if not rec:
        return []
    g, _, _ = ppi_graph("net", ds, net_id, 0)
    cover = [set(c) for c in rec["cover"]]
    ref = [set(c) for c in rec["ref"]]
    tau = jobs.read_ok(RF.TAU_FILE)
    covers = {"base": cover, "OSLOM_R": ref}
    if cover:
        tab = RF.nief(g, cover)
        covers["CAS"] = [c for c in RF.cas(g, cover, tau["CAS"], tab) if c]
        covers["CAS_ADD"] = [a | b for a, b in zip(cover, RF.cas(g, cover, tau["CAS_ADD"], tab))]
    for r, a in rec["adds"].items():
        fc = [set(c) for c in (ref if r == "R_D" else cover)]
        for u, j in a:
            fc[j].add(u)
        covers[r] = fc
    rows = []
    for gold, truth in golds(ds, net_id).items():
        seen = {}
        for r, fc in covers.items():
            sig = frozenset((i, frozenset(c)) for i, c in enumerate(fc))
            if sig not in seen:
                s = metrics.evaluate("test3", g, fc, truth) if fc else {}
                cx = metrics.complex_scores(metrics.restrict(fc, truth), truth)
                seen[sig] = {"onmi": s.get("labeled_onmi_mgh", 0.0), "f1": s.get("labeled_f1", 0.0),
                             "omega": s.get("labeled_omega", 0.0), "onf1": s.get("labeled_onf1", 0.0),
                             "mmr": cx["mmr"], "acc": cx["acc"], "frac": cx["frac"]}
            row = {"dataset": ds, "net_id": net_id, "method": method, "gold": gold, "rule": r, **seen[sig]}
            if r in rec["adds"]:
                base = ref if r == "R_D" else cover
                graded, wrong = P.false_adds(truth, base, rec["adds"][r]) if rec["adds"][r] else (0, 0)
                row.update(threshold=rec["thresholds"][r], added=len(rec["adds"][r]), graded=graded, false_adds=wrong)
            rows.append(row)
    return rows


def ppi_score(biogrid, workers):
    js = [(ds, n, m) for ds, n in ppi_nets(biogrid) for m in MAIN]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for x in pool.map(_ppi_score, js) for r in x]
    write_csv(OUT / "ppi" / "scores.csv", rows)
    print("Đã chấm ppi: %d dòng" % len(rows), flush=True)


def ppi_netstats(biogrid):
    out = []
    for ds, net in ppi_nets(biogrid):
        g, _, _ = ppi_graph("net", ds, net, 0)
        n, m = g.number_of_nodes(), g.number_of_edges()
        ws = [w for _, _, w in g.edges(data="weight")]
        row = {"dataset": ds, "net_id": net, "n": n, "m": m, "density": 2 * m / (n * (n - 1)),
               "weighted": len(set(ws)) > 1, "development": ds == datasets.PPI_DEV}
        for gold, tr in golds(ds, net).items():
            cnt = Counter(u for c in tr for u in c)
            ov = sum(any(len(a & b) for j, b in enumerate(tr) if j != i) for i, a in enumerate(tr))
            row[gold] = {"complexes": len(tr), "overlapping_complexes": ov, "labeled_pct": 100 * len(cnt) / n,
                         "multi_pct": 100 * sum(v > 1 for v in cnt.values()) / max(1, len(cnt))}
        out.append(row)
    return out


# ---------------------------------------------------------------- F: thời gian
T_SETS = ("fresh3", "ego_tw", datasets.LARGE)


# cùng 26 mạng như lượt đo thời gian của bài (10 fresh3, 10 Twitter, 6 mạng N = 5000)
def t_nets(ds):
    nets = datasets.list_networks(ds)
    if ds == "fresh3":
        return sorted(d["net_id"] for d in nets if int(d["replicate"]) == 1 and (int(d["on"]), str(d["om"])) in ((0, ""), (200, "2")))
    if ds == "ego_tw":
        return list(TWITTER_NETS)
    return sorted(d["net_id"] for d in nets)


def t_path(mode, ds, method, net_id):
    return OUT / "timing" / mode / ds / method / ("%s.json" % net_id)


def rss_mb():
    me = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    ch = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    return {"self_mb": me, "children_mb": ch}


def run_tseq(ds, net_id, method):
    S.preload_native_libs()
    g, _, _ = FN.graph_of("net", ds, net_id)
    t_all = clock()
    tb, tf = Counter(), Counter()
    t0 = clock()
    cover, err = FN.detect(method, g)
    tb["detect"] += clock() - t0
    base = ext_scores(g, cover, tb, extras=False)
    nodes = sorted(g)
    n = len(nodes)
    t0 = clock()
    rng = np.random.default_rng(FO.SEED)
    part = rng.permutation(n) % FO.FOLDS
    tf["partition"] += clock() - t0
    top = np.full(n, -np.inf)
    kept = []
    for f in range(FO.FOLDS):
        mask = part == f
        t0 = clock()
        h = FO.redraw(g, mask, rng)
        tf["redraw"] += clock() - t0
        t0 = clock()
        fc, _ = FN.detect(method, h)
        tf["detect"] += clock() - t0
        sc = ext_scores(h, fc, tf, extras=False)
        if sc is not None:
            top[mask] = sc["C"].max(1)[mask]
        kept.append(len(sc["keep"]) if sc else 0)
    t0 = clock()
    t = FN.threshold(top, part, kept, FLOOR)
    adds = adds_of(base, "C", t)
    tf["threshold"] += clock() - t0
    rec = {"status": "ok", "mode": "seq", "dataset": ds, "net_id": net_id, "method": method, "n": n,
           "m": g.number_of_edges(), "detector_error": err, "threshold": fin(t), "added": len(adds),
           "base": dict(tb), "folds": dict(tf), "total": clock() - t_all, "rss": rss_mb(), "clock": "CLOCK_MONOTONIC_RAW"}
    S.check_local_modules()
    jobs.write_json(t_path("seq", ds, method, net_id), rec)
    print("[TIME] seq", ds, net_id, method, "%.1f s" % rec["total"], flush=True)


def _par_fold(args):
    ds, net_id, method, f, seed = args
    S.preload_native_libs()
    t0 = clock()
    g, _, _ = FN.graph_of("net", ds, net_id)
    n = g.number_of_nodes()
    part = np.random.default_rng(FO.SEED).permutation(n) % FO.FOLDS
    mask = part == f
    t1 = clock()
    h = FO.redraw(g, mask, np.random.default_rng([FO.SEED, seed, f]))
    t2 = clock()
    fc, _ = FN.detect(method, h)
    t3 = clock()
    tm = Counter()
    sc = ext_scores(h, fc, tm, extras=False)
    top = sc["C"].max(1)[mask] if sc else np.full(int(mask.sum()), -np.inf)
    return {"fold": f, "top": top.tolist(), "kept": len(sc["keep"]) if sc else 0, "load": t1 - t0, "redraw": t2 - t1,
            "detect": t3 - t2, **dict(tm), "rss": rss_mb()}


def run_tpar(ds, net_id, method, workers):
    S.preload_native_libs()
    workers = int(workers)
    g, _, _ = FN.graph_of("net", ds, net_id)
    t_all = clock()
    tb = Counter()
    t0 = clock()
    cover, err = FN.detect(method, g)
    tb["detect"] += clock() - t0
    base = ext_scores(g, cover, tb, extras=False)
    n = g.number_of_nodes()
    part = np.random.default_rng(FO.SEED).permutation(n) % FO.FOLDS
    t0 = clock()
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(_par_fold, [(ds, net_id, method, f, 0) for f in range(FO.FOLDS)]))
    t_folds = clock() - t0
    top = np.full(n, -np.inf)
    for r in res:
        top[part == r["fold"]] = r["top"]
    t = FN.threshold(top, part, [r["kept"] for r in res], FLOOR)
    adds = adds_of(base, "C", t)
    rec = {"status": "ok", "mode": "par", "workers": workers, "dataset": ds, "net_id": net_id, "method": method, "n": n,
           "detector_error": err, "threshold": fin(t), "added": len(adds), "base": dict(tb), "folds_wall": t_folds,
           "total": clock() - t_all, "fold_parts": [{k: v for k, v in r.items() if k != "top"} for r in res],
           "rss": rss_mb(), "clock": "CLOCK_MONOTONIC_RAW",
           "note": "mỗi phần rút lại dùng rng riêng [SEED, 0, f] để chạy song song; đồ thị phần khác lượt NR tuần tự"}
    S.check_local_modules()
    jobs.write_json(t_path("par%d" % workers, ds, method, net_id), rec)
    print("[TIME] par", workers, ds, net_id, method, "%.1f s" % rec["total"], flush=True)


# ---------------------------------------------------------------- ước tính trước khi chạy
def _e34_cost(kind, ds, method, net_id):
    r = jobs.read_ok(FN.path(kind, ds, method, net_id))
    if not r:
        return None
    return sum(f["detect_seconds"] + f["raw"]["layer_seconds"] for f in r["folds"]) + r["seconds"]["layer"] / 2


def estimate_abl(jobs_):
    cost, miss = 0.0, 0
    per = {}
    for k, ds, n, m in jobs_:
        c = None if ds == PRE_SET else _e34_cost(k, ds, m, n)
        if c is None:
            per.setdefault((ds, m), [])
            miss += 1
            continue
        per.setdefault((ds, m), []).append(c)
        cost += c
    fill = {key: statistics.mean(v) if v else None for key, v in per.items()}
    f3m = {m: statistics.mean(v) for (ds, m), v in per.items() if ds == "fresh3" and v}
    for k, ds, n, m in jobs_:
        if _e34_cost(k, ds, m, n) is None:
            cost += fill.get((ds, m)) or f3m.get(m, 120.0)
    return cost * 1.25


def show_estimate(name, cpu, workers, todo, total):
    print("%s: %d/%d việc chưa xong; ước tính %.1f giờ CPU, khoảng %.1f giờ với %d tiến trình" % (
        name, todo, total, cpu / 3600, cpu / 3600 / workers, workers), flush=True)


# ---------------------------------------------------------------- chạy các pha
def launch(name, todo, workers, path_of, heavy=None, large_workers=1):
    if not todo:
        print("%s: không còn việc" % name, flush=True)
        return
    jobs.run("experiments.q2_supplement", todo, workers=workers, name="q2_%s" % name, time_limit=TIME_LIMIT,
             heavy=heavy, large_workers=large_workers,
             on_fail=lambda j, rc, s: jobs.failure(path_of(j), rc, s, TIME_LIMIT, job=list(j)),
             log_of=lambda j: S.LOGS / "explore" / "q2" / name / ("%s.log" % "_".join(j)))


def phase_ablation(a, sets=ABL_SETS):
    allj = abl_jobs(sets)
    todo = [j for j in allj if not jobs.read_ok(abl_path(*j[:2], j[3], j[2]))]
    show_estimate("ablation (A, B, điểm E) %s" % "+".join(sets), estimate_abl(todo), a.workers, len(todo), len(allj))
    if a.dry_run:
        return
    launch("abl", [("abl",) + j for j in todo], a.workers, lambda j: abl_path(j[1], j[2], j[4], j[3]))
    abl_score(sets, a.workers)


def phase_topo(a):
    allj = abl_jobs((PRE_SET,), ("net",))
    todo = [j for j in allj if not jobs.read_ok(abl_path(*j[:2], j[3], j[2]))]
    show_estimate("topo: kiểm tra trước trên tune2", estimate_abl(todo), a.workers, len(todo), len(allj))
    if a.dry_run:
        return
    launch("topo", [("abl",) + j for j in todo], a.workers, lambda j: abl_path(j[1], j[2], j[4], j[3]))
    abl_score((PRE_SET,), a.workers)


def phase_rsens(a):
    allj = rs_jobs(a.rs_nets)
    todo = [j for j in allj if not jobs.read_ok(rs_path(j[0], j[2], j[1], j[3]))]
    # mỗi lượt: phát hiện + rút lại + điểm trên các hàng bị rút lại; số đo từ các phần của E34 trên fresh2
    per = {}
    for m in MAIN:
        xs = []
        for n in rs_nets(a.rs_nets):
            r = jobs.read_ok(FN.path("net", RS_SET, m, n))
            if r:
                xs.append((sum(f["detect_seconds"] for f in r["folds"]) / 5, sum(f["raw"]["layer_seconds"] for f in r["folds"]) / 5))
        per[m] = (statistics.mean(x for x, _ in xs), statistics.mean(y for _, y in xs)) if xs else (10.0, 20.0)
    runs = RS_RUNS * len(RS) + sum(KS)
    full_eq = RS_RUNS * sum(RS) + len(KS)
    cpu = sum(per[j[2]][0] * runs + per[j[2]][1] * (full_eq + 1) + 1.0 * runs for j in todo)
    show_estimate("r_sens (C) %d mạng" % len(rs_nets(a.rs_nets)), cpu * 1.15, a.workers, len(todo), len(allj))
    if a.dry_run:
        return
    launch("rsens", [("rs",) + j for j in todo], a.workers, lambda j: rs_path(j[1], j[3], j[2], j[4]))
    rs_score(a.rs_nets, a.workers)


def phase_ppi(a):
    allj = ppi_jobs(a.ppi_null_reps, a.ppi_pn_reps, not a.no_biogrid, a.biogrid_nulls)
    todo = [j for j in allj if not jobs.read_ok(ppi_path(j[0], j[1], j[3], j[2], j[4]))]
    # mỗi việc: 1 phủ gốc + 5 phần + 2 null của FN, mỗi lượt gồm phát hiện và điểm; số đo từ E23 (calib_bench, 2 null)
    per = {}
    for ds, net in ppi_nets(False):
        for m in MAIN:
            r = jobs.read_ok(S.RESULTS / "explore" / "calib_bench" / "raw" / "test3" / m / ("%s.json" % net))
            if r:
                per[(net, m)] = r["layer_seconds"] / 2
    cpu = 0.0
    unknown = 0
    for k, ds, net, m, rep in todo:
        if (net, m) in per:
            cpu += per[(net, m)] * (1 + 5 + 2) * 1.6
        else:
            unknown += 1
    show_estimate("ppi (D) BM3", cpu, a.workers, len(todo) - unknown, len(allj))
    if unknown:
        print("  %d việc trên BioGRID (5640 đỉnh, 59748 cạnh): không có số đo trước" % unknown, flush=True)
    if a.dry_run:
        return
    launch("ppi", [("ppi",) + j for j in todo], a.workers, lambda j: ppi_path(j[1], j[2], j[4], j[3], j[5]),
           heavy=lambda j: j[3] in ("biogrid", "krogan2006_extended"), large_workers=a.large_workers)
    ppi_score(not a.no_biogrid, a.workers)


def phase_timing(a):
    seq = [(ds, n, m) for ds in T_SETS for n in t_nets(ds) for m in MAIN]
    par = [(ds, n, m, a.par_workers_large if ds == datasets.LARGE else a.par_workers) for ds, n, m in seq]
    todo_s = [j for j in seq if not jobs.read_ok(t_path("seq", *j[:1], j[2], j[1]))]
    todo_p = [j for j in par if not jobs.read_ok(t_path("par%d" % j[3], j[0], j[2], j[1]))]
    idle = jobs.read_ok(S.RESULTS / "explore" / "final" / "timing_idle.json")
    prev = 0.0
    for ds, n, m in todo_s:
        r = jobs.read_ok(S.RESULTS / "explore" / "final" / "timing_idle" / ds / m / ("%s.json" % n))
        prev += r["total_seq_s"] if r else 600.0
    print("timing (F): %d lượt tuần tự (khoảng %.1f giờ, máy rảnh, từng lượt một) + %d lượt song song (khoảng %.1f giờ)" % (
        len(todo_s), prev / 3600, len(todo_p), prev / 3600 / 2.5), flush=True)
    if idle is None:
        print("  (không có timing_idle.json để ước tính)")
    if a.dry_run:
        return
    launch("tseq", [("tseq",) + j for j in todo_s], 1, lambda j: t_path("seq", j[1], j[3], j[2]))
    launch("tpar", [("tpar",) + j for j in todo_p], 1, lambda j: t_path("par%s" % j[4], j[1], j[3], j[2]))


# ---------------------------------------------------------------- báo cáo
def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(S.ROOT), capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def host():
    out = {"python": platform.python_version(), "os": "%s %s" % (platform.system(), platform.release()), "threads": 1}
    for line in open("/proc/cpuinfo", encoding="utf-8", errors="ignore"):
        if line.lower().startswith("model name"):
            out["cpu"] = line.split(":", 1)[1].strip()
            break
    for line in open("/proc/meminfo", encoding="utf-8"):
        if line.startswith("MemTotal:"):
            out["ram_gib"] = round(int(line.split()[1]) / 1024 ** 2, 1)
    out["omp_num_threads"] = os.environ.get("OMP_NUM_THREADS")
    return out


def num(x):
    return L._num(x)


def f(x, nd=4):
    return P.f(x, nd)


def mean_or_none(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return statistics.mean(xs) if xs else None


def regime(ds):
    return {d["net_id"]: "(%s; %s)" % (d["mu"], d["mu_w"]) for d in datasets.list_networks(ds)}


def pair_test(tab, ds, m, a, b, k, nets=None):
    vals = {}
    for n in (nets or abl_nets(ds, "net")):
        x, y = tab.get((m, a, n)), tab.get((m, b, n))
        if x and y and num(x[k]) is not None and num(y[k]) is not None:
            vals[n] = [(num(x[k]), num(y[k]))]
    if not vals:
        return None
    res = stats.paired(vals)
    res["ci"] = L.boot_ci([a_ - b_ for v in vals.values() for a_, b_ in v])
    return res


def bh_class(res):
    ok = [key for key, v in res.items() if v]
    for key, p in zip(ok, L.bh([res[key]["p"] for key in ok])):
        v = res[key]
        v["p_bh"] = p
        v["class"] = "better" if v["diff"] > 0 and p <= 0.05 else "worse" if v["diff"] < 0 and p <= 0.05 else "no difference"
    return res


def test_rows(res):
    rows = []
    for (m, a, b), v in res.items():
        rows.append([m, "%s − %s" % (NAME[a], NAME[b])] + (["-"] * 7 if not v else [
            "%+.4f" % v["diff"], "[%+.4f; %+.4f]" % v["ci"], "%d/%d/%d" % (v["win"], v["lose"], v["tie"]), stats.fp(v["p"]),
            stats.fp(v.get("p_bh")), v.get("class", "-"), v["n"]]))
    return rows


TEST_HEAD = ["Detector", "comparison", "mean diff", "95% bootstrap CI", "win/lose/tie", "p (Wilcoxon)", "p_BH", "verdict", "nets"]
ABL_RULES = ("RAWP", "NR_BH", "NR_COMP", "NR", "FT13", "FN")
ABL_PAIRS = (("NR", "NR_BH"), ("NR", "NR_COMP"), ("NR_BH", "RAWP"), ("NR_COMP", "RAWP"), ("NR", "FT13"), ("NR", "FN"))
E_RULES = ("NR", "NR_JOINT", "NR_JMEAN", "NR_JUNW")


def raw_records(kind, ds):
    out = {}
    for m in MAIN:
        for n in abl_nets(ds, kind):
            p = abl_path(kind, ds, m, n)
            try:
                out[(m, n)] = json.loads(p.read_text())
            except (OSError, ValueError):
                out[(m, n)] = None
    return out


def count_check(kind, ds, expect):
    recs = raw_records(kind, ds)
    ok = sum(1 for r in recs.values() if r and r.get("status") == "ok")
    bad = sorted("%s/%s: %s" % (m, n, r.get("status")) for (m, n), r in recs.items() if r and r.get("status") != "ok")
    missing = sorted("%s/%s" % key for key, r in recs.items() if r is None)
    assert len(recs) == expect * len(MAIN), (kind, ds, len(recs))
    return {"expected": len(recs), "ok": ok, "failed": bad, "missing": missing}


def far_table(ds, rules):
    out, rows = {}, []
    for kind in KINDS:
        recs = raw_records(kind, ds)
        for m in MAIN:
            row = [kind, m, sum(1 for (mm, _), r in recs.items() if mm == m and r and r.get("status") == "ok")]
            for r in rules:
                x = [rec["rates"][r]["F_nodes"] for (mm, _), rec in recs.items()
                     if mm == m and rec and rec.get("status") == "ok" and r in rec["rates"]]
                out[(kind, m, r)] = {"mean": statistics.mean(x), "max": max(x), "n": len(x)} if x else None
                row.append("%.3f (%.3f)" % (statistics.mean(x), max(x)) if x else "-")
            rows.append(row)
    return out, L._table(["Null kind", "Detector", "graphs"] + [NAME[r] for r in rules], rows)


def abl_section(ds, R, J):
    sp = abl_scores_path(ds)
    if not sp.exists():
        return
    rows = read_csv(sp)
    tab = {(r["method"], r["rule"], r["net_id"]): r for r in rows}
    recs = raw_records("net", ds)
    R += ["## A. Ablation on %s (%d networks)" % (datasets.LABEL[ds], len(abl_nets(ds, "net"))), ""]
    cnt = {k: count_check(k, ds, len(abl_nets(ds, k))) for k in ("net",) + KINDS}
    J["raw_counts"]["abl_%s" % ds] = cnt
    R += ["Raw files: " + "; ".join("%s %d/%d ok%s" % (k, v["ok"], v["expected"], (", failed: " + ", ".join(v["failed"])) if v["failed"] else "")
                                    for k, v in cnt.items()), ""]
    fails = sorted((m, n) for (m, n), r in recs.items() if r and r.get("status") != "ok")
    if fails:
        same = {"%s/%s" % x: jobs.read_ok(FN.path("net", ds, *x)) is None for x in fails}
        J["tables"]["abl_failed_%s" % ds] = {k: {"e34_also_failed": v} for k, v in same.items()}
        R += ["Failed jobs on the original graphs: " + "; ".join("%s (E34 record for this network: %s)" % (k, "also failed, no cover" if v else "ok")
                                                                for k, v in same.items()) +
              ". The network is left out of that detector's means and paired tests only, as in E34.", ""]
    rep = Counter()
    for r in recs.values():
        if r and r.get("repro"):
            for mine, v in r["repro"].items():
                rep[(mine, "same")] += v["adds"] and v["threshold"]
                rep[(mine, "all")] += 1
    if rep:
        R += ["Reproduction against E34 (same stored base cover, same fold seed): " + ", ".join(
            "%s %d/%d identical" % (NAME[mine], rep[(mine, "same")], rep[(mine, "all")]) for mine, _ in REPRO if rep[(mine, "all")]), ""]
        J["tables"]["abl_repro_%s" % ds] = {NAME[mine]: [rep[(mine, "same")], rep[(mine, "all")]] for mine, _ in REPRO}
    far, far_md = far_table(ds, ABL_RULES + E_RULES[1:])
    J["tables"]["abl_far_%s" % ds] = {"|".join(k): v for k, v in far.items()}
    metr = ("onmi", "onf1", "omega", "f1")
    head = ["Detector", "variant"] + ["ONMI", "ONF1", "Omega", "Avg F1", "FDP_add", "adds/net", "t* median [IQR]", "no t*"]
    trows, jt = [], {}
    for m in MAIN:
        for r in ("base",) + ABL_RULES:
            xs = [x for (mm, rr, _), x in tab.items() if mm == m and rr == r]
            means = [mean_or_none([num(x[k]) for x in xs]) for k in metr]
            if r == "base":
                trows.append([m, NAME[r]] + [f(v) for v in means] + ["-"] * 4)
                jt["%s|%s" % (m, r)] = dict(zip(metr, means))
                continue
            g_ = sum(int(num(x["graded"]) or 0) for x in xs)
            w_ = sum(int(num(x["false_adds"]) or 0) for x in xs)
            ts = [unfin(num(x["threshold"])) for x in xs]
            mi = med_iqr(ts)
            noth = sum(1 for t in ts if not np.isfinite(t))
            trows.append([m, NAME[r]] + [f(v) for v in means] + [
                f(w_ / g_, 3) if g_ else "-", "%.1f" % statistics.mean(int(num(x["added"])) for x in xs),
                "%.2f [%.2f; %.2f]" % (mi["median"], mi["q1"], mi["q3"]) if mi else "-", noth])
            jt["%s|%s" % (m, r)] = dict(zip(metr, means), fdp_add=w_ / g_ if g_ else None,
                                         adds=statistics.mean(int(num(x["added"])) for x in xs), t_star=mi, no_threshold=noth)
    J["tables"]["abl_%s" % ds] = jt
    R += ["### Mean scores, false-discovery proportion of additions, thresholds", "",
          "FDP_add = false memberships among added memberships with a labelled node (pooled over networks). "
          "t* from the 5 node-resampling folds (α = 0.02, floor 0.5); FT-1.3 fixed; FN-Full threshold reused from E34 "
          "(two full CCM nulls, α = 0.025).", ""]
    R += L._table(head, trows) + [""]
    R += ["### False-addition rate on resampled nodes (mean (max) over graphs)", ""] + far_md + [""]
    res = bh_class({(m, a, b): pair_test(tab, ds, m, a, b, "onmi") for a, b in ABL_PAIRS for m in MAIN})
    J["tests"]["abl_%s_onmi" % ds] = {"%s|%s-%s" % k: v for k, v in res.items()}
    R += ["### Paired tests on ONMI (two-sided Wilcoxon signed-rank, BH over %d comparisons, q = 0.05; bootstrap CI 10 000)" % len(res), ""]
    R += L._table(TEST_HEAD, test_rows(res)) + [""]
    res2 = bh_class({(m, a, b): pair_test(tab, ds, m, a, b, "onf1") for a, b in ABL_PAIRS for m in MAIN})
    J["tests"]["abl_%s_onf1" % ds] = {"%s|%s-%s" % k: v for k, v in res2.items()}
    R += ["### Same tests on ONF1", ""] + L._table(TEST_HEAD, test_rows(res2)) + [""]
    shared = [r["seconds"] for r in recs.values() if r and r.get("status") == "ok"]
    if shared:
        comp = lambda key, part: [s[part].get(key, 0.0) for s in shared]
        R += ["### Time (seconds per network, all detectors; measured during the 5-process batch, not the timing protocol)", "",
              "All calibrated variants share the same five detector reruns; they differ only in the scoring step.", ""]
        R += L._table(["step", "median", "IQR"], [[k, "%.2f" % med_iqr(v)["median"], "[%.2f; %.2f]" % (med_iqr(v)["q1"], med_iqr(v)["q3"])]
                                                   for k, v in (("fold redraw", comp("redraw", "folds")), ("fold detection", comp("detect", "folds")),
                                                                ("CCM + law (base+folds)", [a + b for a, b in zip(comp("ccm", "base"), comp("ccm", "folds"))]),
                                                                ("compound Poisson (base+folds)", [a + b for a, b in zip(comp("panjer", "base"), comp("panjer", "folds"))]),
                                                                ("EM share (base+folds)", [a + b for a, b in zip(comp("em", "base"), comp("em", "folds"))]),
                                                                ("BH (base+folds)", [a + b for a, b in zip(comp("bh", "base"), comp("bh", "folds"))]),
                                                                ("extra variants (all)", [a + b for a, b in zip(comp("joint", "base"), comp("joint", "folds"))]))
                                                   if med_iqr(v)]) + [""]


def pres_section(R, J):
    out = {}
    for ds in ABL_SETS:
        recs = raw_records("net", ds)
        if not any(recs.values()):
            continue
        reg = regime(ds) if ds != "ego_tw" else {n: "Twitter" for n in abl_nets(ds, "net")}
        keys = ("onmi", "f1", "elig_ratio", "deg_dev", "str_dev", "deg_absdev", "str_absdev", "spearman",
                "onmi_truth_base", "onmi_truth_fold")
        rows = []
        for m in MAIN:
            for rg in sorted(set(reg.values())) + ["all"]:
                vals = {k: [] for k in keys}
                for (mm, n), r in recs.items():
                    if mm != m or not r or r.get("status") != "ok" or (rg != "all" and reg[n] != rg):
                        continue
                    for p in r["preservation"]:
                        for k in keys:
                            if p.get(k) is not None:
                                vals[k].append(p[k])
                st = {k: med_iqr(v) for k, v in vals.items()}
                out["%s|%s|%s" % (ds, m, rg)] = st
                cell = lambda k, nd=3: "%.*f [%.*f; %.*f]" % (nd, st[k]["median"], nd, st[k]["q1"], nd, st[k]["q3"]) if st[k] else "-"
                keep = "-"
                if st["onmi_truth_base"] and st["onmi_truth_fold"]:
                    keep = "%.0f%%" % (100 * st["onmi_truth_fold"]["median"] / st["onmi_truth_base"]["median"]) if st["onmi_truth_base"]["median"] > 0 else "-"
                rows.append([m, rg, cell("onmi"), cell("f1"), cell("elig_ratio", 2), cell("deg_dev"), cell("str_dev"), cell("spearman"),
                             cell("onmi_truth_base"), cell("onmi_truth_fold"), keep])
        R += ["## B. What 20%% node resampling preserves (%s, per fold, median [IQR])" % datasets.LABEL[ds], "",
              "ONMI/F1: original cover vs fold cover, both restricted to the untouched nodes V \\ F_k (communities with ≥ 2 untouched nodes). "
              "Eligible ratio: eligible communities (2..n/2) in the fold cover over the original cover. Degree/strength: relative change of "
              "the mean over V \\ F_k. Spearman: σ(u, C) on V \\ F_k for community pairs matched with Jaccard ≥ 0.5 (cells where either "
              "score > 0). Last three columns: detector ONMI against the ground truth on untouched nodes, original graph vs fold graph.", ""]
        R += L._table(["Detector", "regime", "ONMI orig vs fold", "Avg F1", "eligible ratio", "Δ mean degree", "Δ mean strength",
                       "Spearman σ", "ONMI truth (orig)", "ONMI truth (fold)", "fold/orig"], rows) + [""]
    J["tables"]["preservation"] = out


def topo_section(R, J):
    out = {}
    for ds in (PRE_SET,) + ABL_SETS:
        sp = abl_scores_path(ds)
        if not sp.exists():
            continue
        tab = {(r["method"], r["rule"], r["net_id"]): r for r in read_csv(sp)}
        reg = regime(ds) if ds != "ego_tw" else {n: "Twitter" for n in abl_nets(ds, "net")}
        rows = []
        for m in MAIN:
            for rg in sorted(set(reg.values())) + (["all"] if len(set(reg.values())) > 1 else []):
                nets = [n for n in abl_nets(ds, "net") if rg == "all" or reg[n] == rg]
                row = [m, rg]
                for r in ("base",) + E_RULES:
                    v = mean_or_none([num(tab[(m, r, n)]["onmi"]) for n in nets if (m, r, n) in tab])
                    row.append(f(v))
                    out["%s|%s|%s|%s|onmi" % (ds, m, rg, r)] = v
                for r in E_RULES:
                    xs = [tab[(m, r, n)] for n in nets if (m, r, n) in tab]
                    g_ = sum(int(num(x["graded"]) or 0) for x in xs)
                    w_ = sum(int(num(x["false_adds"]) or 0) for x in xs)
                    row.append(f(w_ / g_, 3) if g_ else "-")
                    out["%s|%s|%s|%s|fdp" % (ds, m, rg, r)] = w_ / g_ if g_ else None
                rows.append(row)
        title = "pre-check on tune2 (development data; regimes all have μ_w ≤ μ_t)" if ds == PRE_SET else datasets.LABEL[ds]
        R += ["## E. Joint count-and-weight test, %s" % title, ""]
        if ds == PRE_SET:
            cnt = {"net": count_check("net", ds, len(abl_nets(ds, "net")))}
            J["raw_counts"]["abl_%s" % ds] = cnt
            R += ["Raw files: net %d/%d ok%s" % (cnt["net"]["ok"], cnt["net"]["expected"],
                                                (", failed: " + ", ".join(cnt["net"]["failed"])) if cnt["net"]["failed"] else ""), ""]
        if ds == "fresh3":
            R += ["fresh3 was used to find the (0.2; 0.4) failure (E34_EXTRA), so these numbers are post hoc and exploratory.", ""]
        R += L._table(["Detector", "regime"] + ["ONMI " + NAME[r] for r in ("base",) + E_RULES] + ["FDP " + NAME[r] for r in E_RULES], rows) + [""]
        res = bh_class({(m, "NR_JOINT", "NR"): pair_test(tab, ds, m, "NR_JOINT", "NR", "onmi") for m in MAIN})
        J["tests"]["topo_%s" % ds] = {"%s|%s-%s" % k: v for k, v in res.items()}
        R += ["Paired test NR-Joint − NR-Full on ONMI (exploratory):", ""] + L._table(TEST_HEAD, test_rows(res)) + [""]
        if ds != PRE_SET:
            far, md = far_table(ds, E_RULES)
            R += ["False-addition rate on resampled nodes:", ""] + md + [""]
    J["tables"]["topo"] = out


def rs_section(R, J, count):
    sp = OUT / "rsens" / "scores.csv"
    if not sp.exists():
        return
    rows = read_csv(sp)
    nets = rs_nets(count)
    out = {}
    trows = []
    for proto, keys in (("c1", ["%g" % r for r in RS]), ("c2", ["%d" % k for k in KS])):
        for m in MAIN:
            for key in keys:
                recs = [jobs.read_ok(rs_path("net", m, n, s)) for n in nets for s in RS_SEEDS]
                recs = [r for r in recs if r]
                pn = [jobs.read_ok(rs_path("pn0.2", m, n, 0)) for n in nets]
                pn = [r for r in pn if r]
                ths = {}
                for r in recs:
                    ths.setdefault(r["net_id"], []).append(unfin(r[proto][key]["threshold"]))
                sds = [statistics.pstdev([t for t in v if np.isfinite(t)]) for v in ths.values() if sum(np.isfinite(t) for t in v) >= 2]
                mts = [statistics.mean([t for t in v if np.isfinite(t)]) for v in ths.values() if any(np.isfinite(t) for t in v)]
                pres = [x for r in recs for x in r[proto][key]["onmi_pres"] if x is not None]
                sc = [x for x in rows if x["method"] == m and x["protocol"] == proto and x["setting"] == key]
                g_ = sum(int(num(x["graded"]) or 0) for x in sc)
                w_ = sum(int(num(x["false_adds"]) or 0) for x in sc)
                far = [r[proto][key]["F_nodes"] for r in pn]
                cell = {"r": float(key) if proto == "c1" else 1 / int(key), "onmi_pres": mean_or_none(pres),
                        "R": mean_or_none([r[proto][key]["R"] for r in recs]),
                        "t_mean": mean_or_none(mts), "t_sd_seeds": mean_or_none(sds),
                        "no_t": sum(1 for v in ths.values() for t in v if not np.isfinite(t)),
                        "far_pn02": mean_or_none(far), "far_pn02_max": max(far) if far else None,
                        "onmi": mean_or_none([num(x["onmi"]) for x in sc]), "fdp_add": w_ / g_ if g_ else None,
                        "seconds": mean_or_none([r[proto][key]["seconds"] for r in recs])}
                out["%s|%s|%s" % (proto, m, key)] = cell
                trows.append([proto, m, key if proto == "c1" else "K=%s (r=%.2f)" % (key, 1 / int(key)), f(cell["onmi_pres"], 3),
                              f(cell["R"], 0), f(cell["t_mean"], 3), f(cell["t_sd_seeds"], 3), cell["no_t"],
                              "%s (%s)" % (f(cell["far_pn02"], 3), f(cell["far_pn02_max"], 3)), f(cell["onmi"]), f(cell["fdp_add"], 3),
                              f(cell["seconds"], 0)])
    base = {m: mean_or_none([num(x["onmi"]) for x in rows if x["method"] == m and x["protocol"] == "base"]) for m in MAIN}
    J["tables"]["r_sens"] = {"cells": out, "base_onmi": base, "nets": nets}
    R += ["## C. Resampling fraction (%s, %d networks, replicate 1; %d partition seeds; FAR under 20%% partial null, seed 0)" % (
        datasets.LABEL[RS_SET], len(nets), len(RS_SEEDS)), "",
          "c1: fixed budget of %d reruns, each on an independent random node set of size round(r·n); c2: disjoint K-fold partition (K reruns). "
          "Base ONMI: %s." % (RS_RUNS, ", ".join("%s %s" % (m, f(v)) for m, v in base.items())), ""]
    R += L._table(["protocol", "Detector", "r", "ONMI preserved", "|R|", "t* mean", "t* SD (seeds)", "no t*", "FAR pn0.2 mean (max)",
                   "ONMI", "FDP_add", "seconds/net"], trows) + [""]
    rep = [jobs.read_ok(rs_path("net", m, n, 0)) for n in nets for m in MAIN]
    same = [r["repro_D"] for r in rep if r and "repro_D" in r]
    if same:
        eq = sum(1 for x in same if (x["stored"] is None and x["c2_K5"] is None) or
                 (x["stored"] is not None and x["c2_K5"] is not None and abs(x["stored"] - x["c2_K5"]) <= 1e-9))
        R += ["Check: c2 with K = 5 and seed 0 is the paper's NR; its threshold equals the stored E34 threshold in %d/%d cases." % (eq, len(same)), ""]
        J["tables"]["r_sens_repro"] = [eq, len(same)]


def ppi_section(R, J, a):
    sp = OUT / "ppi" / "scores.csv"
    if not sp.exists():
        return
    rows = read_csv(sp)
    ns = ppi_netstats(not a.no_biogrid)
    J["tables"]["ppi_networks"] = ns
    R += ["## D. Protein networks", "",
          "BM3 networks (Collins 2007, Gavin 2006, Krogan 2006 core/extended; weighted; ClusterONE data set, Nepusz et al. 2012) were "
          "already used in earlier DOT-CCM work, so they are not new data. BioGRID (ppi_dev) is unweighted and was used for method development: "
          "descriptive only. Scored on labelled proteins (as for Twitter/Facebook).", ""]
    R += L._table(["network", "n", "m", "density", "weighted", "gold", "complexes", "overlapping complexes", "% nodes labelled", "% labelled in ≥2"],
                  [[x["net_id"], x["n"], x["m"], "%.4f" % x["density"], x["weighted"], g, x[g]["complexes"], x[g]["overlapping_complexes"],
                    "%.1f" % x[g]["labeled_pct"], "%.1f" % x[g]["multi_pct"]] for x in ns for g in GOLDS if g in x]) + [""]
    out = {}
    for gold in GOLDS:
        sub = [x for x in rows if x["gold"] == gold]
        if not sub:
            continue
        trows = []
        for ds, net in ppi_nets(not a.no_biogrid):
            for m in MAIN:
                for r in PPI_RULES:
                    x = next((y for y in sub if y["net_id"] == net and y["method"] == m and y["rule"] == r), None)
                    if not x:
                        continue
                    fdp = int(num(x.get("false_adds")) or 0) / int(num(x.get("graded")) or 0) if num(x.get("graded")) else None
                    cell = {k: num(x[k]) for k in ("onmi", "f1", "omega", "onf1", "mmr", "acc")}
                    cell.update(fdp_add=fdp, added=num(x.get("added")))
                    out["%s|%s|%s|%s" % (gold, net, m, r)] = cell
                    trows.append([net, m, NAME.get(r, r)] + [f(cell[k], 3) for k in ("onmi", "f1", "omega", "onf1", "mmr")] +
                                 [f(fdp, 3), "-" if cell["added"] is None else "%d" % cell["added"]])
        R += ["### Gold standard %s" % gold, ""]
        R += L._table(["network", "Detector", "rule", "ONMI", "F1", "Omega", "ONF1", "MMR", "FDP_add", "adds"], trows) + [""]
    J["tables"]["ppi_scores"] = out
    far, frows = {}, []
    for ds, net in ppi_nets(not a.no_biogrid):
        for kind in ("null", "pn0.2"):
            reps = a.ppi_null_reps if kind == "null" else a.ppi_pn_reps
            for m in MAIN:
                rs = [jobs.read_ok(ppi_path(kind, ds, m, net, r)) for r in range(reps)]
                rs = [r for r in rs if r]
                if not rs:
                    continue
                row = [net, kind, m, len(rs)]
                for rule in ("FT05", "FT13", "FN", "NR", "FRAC", "RAWP", "NR_BH", "NR_COMP", "NR_JOINT", "FIT", "CAS", "CAS_ADD", "OSLOM_R",
                             "R_D", "R_D_total"):
                    x = [r["rates"][rule] for r in rs if rule in r["rates"]]
                    far["%s|%s|%s|%s" % (net, kind, m, rule)] = {"mean": mean_or_none(x), "max": max(x) if x else None, "n": len(x)}
                    row.append("%.3f (%.3f)" % (statistics.mean(x), max(x)) if x else "-")
                frows.append(row)
    J["tables"]["ppi_far"] = far
    if frows:
        R += ["### False-addition rate on resampled nodes, protein networks (mean (max))", "",
              "OSLOM-R+NR (step) counts only the NR step; OSLOM-R+NR (total) compares the final cover with the detector's own cover.", ""]
        R += L._table(["network", "null", "Detector", "graphs"] + [NAME.get(r, r) for r in ("FT05", "FT13", "FN", "NR", "FRAC", "RAWP", "NR_BH",
                                                                                           "NR_COMP", "NR_JOINT", "FIT", "CAS", "CAS_ADD", "OSLOM_R")] +
                      ["OSLOM-R+NR (step)", "OSLOM-R+NR (total)"], frows) + [""]


def timing_section(R, J, a):
    out = {}
    rows = []
    for ds in T_SETS:
        for m in MAIN:
            seq = [jobs.read_ok(t_path("seq", ds, m, n)) for n in t_nets(ds)]
            seq = [r for r in seq if r]
            w = a.par_workers_large if ds == datasets.LARGE else a.par_workers
            par = [jobs.read_ok(t_path("par%d" % w, ds, m, n)) for n in t_nets(ds)]
            par = [r for r in par if r]
            if not seq:
                continue
            comp = {"detect (base)": [r["base"].get("detect", 0) for r in seq],
                    "detect (5 folds)": [r["folds"].get("detect", 0) for r in seq],
                    "redraw": [r["folds"].get("redraw", 0) for r in seq],
                    "CCM + κ": [r["base"].get("ccm", 0) + r["folds"].get("ccm", 0) for r in seq],
                    "compound Poisson": [r["base"].get("panjer", 0) + r["folds"].get("panjer", 0) for r in seq],
                    "BH": [r["base"].get("bh", 0) + r["folds"].get("bh", 0) for r in seq],
                    "EM share": [r["base"].get("em", 0) + r["folds"].get("em", 0) for r in seq],
                    "total (sequential)": [r["total"] for r in seq]}
            if par:
                comp["wall, %d processes" % w] = [r["total"] for r in par]
                comp["peak RSS per process (MB)"] = [max([p["rss"]["self_mb"] + p["rss"]["children_mb"] for p in r["fold_parts"]]) for r in par]
                comp["sum of peak RSS (MB)"] = [r["rss"]["self_mb"] + r["rss"]["children_mb"] +
                                                sum(p["rss"]["self_mb"] + p["rss"]["children_mb"] for p in r["fold_parts"]) for r in par]
            st = {k: med_iqr(v) for k, v in comp.items()}
            out["%s|%s" % (ds, m)] = st
            rows += [[datasets.LABEL[ds], m, k, "%.2f [%.2f; %.2f]" % (v["median"], v["q1"], v["q3"])] for k, v in st.items() if v]
    J["tables"]["timing"] = out
    if rows:
        R += ["## F. Running time of NR, single-threaded, idle machine (median [IQR], seconds)", "",
              "Each step timed with CLOCK_MONOTONIC_RAW, one run at a time. Parallel wall time: the five folds dispatched to a process pool "
              "(one BLAS/OpenMP thread each); each fold uses its own random stream, so fold graphs differ from the sequential run.", ""]
        R += L._table(["set", "Detector", "step", "seconds"], rows) + [""]
        idle = jobs.read_ok(S.RESULTS / "explore" / "final" / "timing_idle.json")
        if idle:
            J["tables"]["timing_previous_estimate"] = {ds: {m: v["total_par_s"] for m, v in x.items()} for ds, x in idle["sets"].items()}


EXPECT = {"tune2": {"net": 25}, "fresh3": {"net": 100, "null": 12, "pn0.2": 25, "pn0.5": 25},
          "ego_tw": {"net": 100, "null": 25, "pn0.2": 25, "pn0.5": 25}}
SCOPE = ("Scope: parts A (ablation), B (what node resampling preserves) and E (joint count-and-weight test, exploratory). "
         "Parts C (resampling fraction), D (protein networks) and F (timing protocol) of PLAN_Q2.md were not run here; "
         "later versions of them are in results/q1 (G5, G4 and G6).")


def score_check(ds):
    want = Counter({(m, n): 1 + len(r["adds"]) for (m, n), r in raw_records("net", ds).items() if r and r.get("status") == "ok"})
    got = Counter((x["method"], x["net_id"]) for x in read_csv(abl_scores_path(ds)))
    assert got == want, (ds, sorted(set(got.items()) ^ set(want.items()))[:5])
    return sum(want.values())


def report(a):
    L.BOOT_SEED = 2051
    J = {"status": "ok", "host": host(), "git_commit": git_commit(),
         "scope": {"run": ["A", "B", "E"], "not_run": ["C", "D", "F"], "note": SCOPE},
         "seeds": {"fold": FO.SEED, "null_E34": FN.NULL_SEED, "partial_null": PN.SEED, "bootstrap": L.BOOT_SEED},
         "raw_counts": {}, "tables": {}, "tests": {}, "checks": []}
    R = ["# Q2 supplement: parts A, B and E", "", SCOPE, "",
         "Generated by `python3 -m experiments.q2_supplement --phase report`. Plan: `PLAN_Q2.md`. "
         "Every number below is computed from the raw JSON files under `results/explore/q2/`.", ""]
    for ds in ABL_SETS:
        abl_section(ds, R, J)
    pres_section(R, J)
    topo_section(R, J)
    for ds, want in EXPECT.items():
        key = "abl_%s" % ds
        assert abl_scores_path(ds).exists(), ds
        assert key in J["raw_counts"], key
        for kind, n in want.items():
            assert J["raw_counts"][key][kind]["expected"] == n * len(MAIN), (ds, kind)
        J["checks"].append("%s: network counts %s; score rows match ok raw files (%d rows)" % (
            ds, ", ".join("%s %d" % kv for kv in want.items()), score_check(ds)))
    bad = []
    for key, v in J["raw_counts"].items():
        for kind, c in v.items():
            assert c["ok"] + len(c["failed"]) + len(c["missing"]) == c["expected"], (key, kind)
            if c["failed"] or c["missing"]:
                bad.append("**%s %s: %d failed, %d missing (listed above)**" % (key, kind, len(c["failed"]), len(c["missing"])))
    J["checks"].append("failed or missing raw files: %s" % ("; ".join(bad) if bad else "none"))
    R += ["## Checks", ""] + ["- " + x for x in J["checks"]] + [""]
    jobs.write_json(SUMMARY, J)
    REPORT.write_text("\n".join(R) + "\n", encoding="utf-8")
    print("Đã ghi %s và %s" % (REPORT, SUMMARY), flush=True)


# ---------------------------------------------------------------- giao diện
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("ablation", "r_sens", "ppi", "topo", "timing", "report", "score"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--large-workers", type=int, default=2)
    ap.add_argument("--sets", nargs="*", default=list(ABL_SETS))
    ap.add_argument("--rs-nets", type=int, default=25)
    ap.add_argument("--ppi-null-reps", type=int, default=10)
    ap.add_argument("--ppi-pn-reps", type=int, default=20)
    ap.add_argument("--no-biogrid", action="store_true")
    ap.add_argument("--biogrid-nulls", action="store_true")
    ap.add_argument("--par-workers", type=int, default=5)
    ap.add_argument("--par-workers-large", type=int, default=2)
    a = ap.parse_args(argv)
    if a.phase == "ablation":
        phase_ablation(a, tuple(a.sets))
    elif a.phase == "topo":
        phase_topo(a)
    elif a.phase == "r_sens":
        phase_rsens(a)
    elif a.phase == "ppi":
        phase_ppi(a)
    elif a.phase == "timing":
        phase_timing(a)
    elif a.phase == "score":
        abl_score(tuple(a.sets), a.workers)
    else:
        report(a)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "one":
        what, args = sys.argv[2], sys.argv[3:]
        {"abl": run_abl, "rs": run_rs, "ppi": run_ppi, "tseq": run_tseq, "tpar": run_tpar}[what](*args)
    else:
        main()
