# E33 (DEV_E31_E33.md, thăm dò trên tune2): hiệu chỉnh bằng đỉnh null giữa cấu trúc thật (quy tắc D).
# Chia đỉnh của g thành K phần; với mỗi phần F, rút lại từ CCM(g) mọi cặp có một đầu trong F, chạy lại thuật toán, tính điểm;
# ngưỡng = giá trị nhỏ nhất >= sàn để tỉ lệ đỉnh rút lại (gộp K phần) có điểm lớn nhất >= ngưỡng không quá alpha.
#   python3 -m experiments.explore_fold dev run|report|choose
from __future__ import annotations

import argparse
import statistics
import sys
import zlib

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import explore_audit, explore_calib as CAL, explore_post as P

OUT = S.RESULTS / "explore" / "fold"
FOLDS = 5
SEED = 51000
SCORES = ("C", "FRAC_C")
KEEP_MIN = {"C": 0.3, "FRAC_C": 0.1}
PN_SEED = 41000
PN_FRAC = 0.2
NULL_SEED = 42000


# rút lại mọi cặp có ít nhất một đầu trong mask từ CCM(g); các cạnh khác giữ nguyên
def redraw(g, mask, rng):
    import dotccm
    import networkx as nx
    from dotccm.ccm import CCM
    model = CCM(g)
    n = len(model.nodes)
    h = nx.Graph()
    h.add_nodes_from(model.nodes)
    h.add_weighted_edges_from((u, v, w) for u, v, w in g.edges(data="weight") if not (mask[model.idx[u]] or mask[model.idx[v]]))
    for i in range(n - 1):
        j = np.arange(i + 1, n)
        if not mask[i]:
            j = j[mask[j]]
        if not j.size:
            continue
        p = np.minimum(1.0, model.d[i] * model.d[j] / model.dT)
        hit = rng.random(j.size) < p
        if not hit.any():
            continue
        jj = j[hit]
        f = model.s[i] * model.s[jj] / model.sT / p[hit]
        z = rng.gamma(1.0 / model.kappa, model.kappa, size=jj.size) if model.kappa > 0 else np.ones(jj.size)
        h.add_weighted_edges_from((model.nodes[i], model.nodes[k], float(w)) for k, w in zip(jj, f * z))
    return dotccm.canonical_graph(h)


def fold_tops(g, method, seed=SEED):
    nodes = sorted(g)
    n = len(nodes)
    rng = np.random.default_rng(seed)
    part = rng.permutation(n) % FOLDS
    tops = {k: np.full(n, -np.inf) for k in SCORES}
    info = []
    for k in range(FOLDS):
        t0 = jobs.clock()
        mask = part == k
        h = redraw(g, mask, rng)
        rec = {"fold": k}
        try:
            cover = explore_audit.detect(method, h)
        except Exception as e:
            cover, rec["detector_error"] = [], "%s: %s" % (type(e).__name__, e)
        sc = P.all_scores(h, cover)
        if sc is not None:
            assert sc["nodes"] == nodes
            for s in SCORES:
                tops[s][mask] = sc[s].max(1)[mask]
        rec.update(K=len(cover), kept=len(sc["keep"]) if sc else 0, seconds=jobs.clock() - t0)
        info.append(rec)
    return tops, info


def pick(top, floor, alpha):
    for c in sorted({floor} | {float(v) for v in top if np.isfinite(v) and v > floor}):
        if float((top >= c).mean()) <= alpha:
            return c
    return float("inf")


# các cặp (u, C, điểm) đủ cao để có thể được thêm ở ngưỡng bất kỳ đang xét
def cells(sc, s):
    if sc is None:
        return []
    i, j = np.nonzero(sc[s] >= KEEP_MIN[s])
    return [[sc["nodes"][a], sc["keep"][b], float(sc[s][a, b])] for a, b in zip(i, j)]


def finite(x):
    return [float(v) if np.isfinite(v) else None for v in x]


# ----- thăm dò trên tune2 (dữ liệu phát triển) -----
DEV = "tune2"
KINDS = ("net", "pnull", "null")


def dev_nets():
    return [d["net_id"] for d in datasets.list_networks(DEV) if int(d["replicate"]) == 1 and (int(d["on"]), str(d["om"])) in
            ((0, ""), (300, "2"))]


def dev_path(kind, method, net_id):
    return OUT / "dev" / kind / method / ("%s.json" % net_id)


def graph_of(kind, ds, net_id):
    import dotccm
    g0, truth = datasets.load(ds, net_id)
    g = dotccm.canonical_graph(g0)
    if kind == "net":
        return g, truth, None
    rng = np.random.default_rng([PN_SEED if kind == "pnull" else NULL_SEED, zlib.crc32(net_id.encode())])
    n = g.number_of_nodes()
    mask = np.zeros(n, dtype=bool)
    mask[rng.choice(n, size=int(round(PN_FRAC * n)), replace=False) if kind == "pnull" else slice(None)] = True
    nodes = sorted(g)
    return redraw(g, mask, rng), truth, {nodes[i] for i in np.nonzero(mask)[0]}


def dev_one(kind, net_id, method):
    S.preload_native_libs()
    g, _, F = graph_of(kind, DEV, net_id)
    t0 = jobs.clock()
    try:
        cover, err = explore_audit.detect(method, g), None
    except Exception as e:
        cover, err = [], str(e)
    sc = P.all_scores(g, cover)
    tops, info = fold_tops(g, method)
    th, cal = P.calibrate(g, method)
    S.check_local_modules()
    jobs.write_json(dev_path(kind, method, net_id), {
        "status": "ok", "kind": kind, "net_id": net_id, "method": method, "n": g.number_of_nodes(), "F": sorted(F) if F else None,
        "cover": [sorted(c) for c in cover], "detector_error": err, "cells": {s: cells(sc, s) for s in SCORES},
        "tops": {s: finite(tops[s]) for s in SCORES}, "folds": info, "calibration": cal,
        "t_null": {s: (th[s] if np.isfinite(th[s]) else None) for s in SCORES}, "seconds": jobs.clock() - t0})
    print("[DONE]", kind, net_id, method)


def dev_run(workers):
    todo = [("dev", k, n, m) for k in KINDS for n in dev_nets() for m in P.MAIN if not jobs.read_ok(dev_path(k, m, n))]
    jobs.run("experiments.explore_fold", todo, workers=workers, name="explore_fold_dev", time_limit=14400,
             on_fail=lambda j, rc, s: jobs.failure(dev_path(j[1], j[3], j[2]), rc, s, 14400, net_id=j[2], method=j[3]),
             log_of=lambda j: S.LOGS / "explore" / "fold" / ("%s.log" % "_".join(j)))


def dev_report():
    from bench import metrics
    al = (0.025, 0.04, 0.05)
    rules = ["base", "C"] + ["D%g" % a for a in al] + ["q05", "FRAC_D0.05"]
    acc = {}
    for m in P.MAIN:
        for k in KINDS:
            for n in dev_nets():
                r = jobs.read_ok(dev_path(k, m, n))
                if not r:
                    continue
                top = {s: np.array([-np.inf if v is None else v for v in r["tops"][s]]) for s in SCORES}
                inf = float("inf")
                ths = {"base": ("C", inf), "C": ("C", r["t_null"]["C"] or inf), "q05": ("C", max(1.30103, r["t_null"]["C"] or inf)),
                       "FRAC_D0.05": ("FRAC_C", pick(top["FRAC_C"], 0.15, 0.05))}
                ths.update({"D%g" % a: ("C", pick(top["C"], CAL.T_MIN, a)) for a in al})
                g, truth, _ = graph_of(k, DEV, n) if k == "net" else (None, None, None)
                cover = [set(c) for c in r["cover"]]
                for name in rules:
                    s, t = ths[name]
                    adds = [(u, j) for u, j, v in r["cells"][s] if v >= t]
                    if k == "net":
                        fin = [set(c) for c in cover]
                        for u, j in adds:
                            fin[j].add(u)
                        tot, wrong = P.false_adds([set(c) for c in truth], cover, adds)
                        x = (metrics.evaluate(DEV, g, fin, truth)["onmi_mgh"], len(adds), wrong, t)
                    else:
                        F = set(r["F"])
                        x = (len({u for u, _ in adds if u in F}) / len(F), len(adds), 0, t)
                    acc.setdefault((k, m, name), []).append(x)
    for k in KINDS:
        print("\n== %s (%s)" % (k, "ONMI / FDP thêm / thêm mỗi mạng" if k == "net" else "tỉ lệ đỉnh null bị thêm, trung bình (lớn nhất)"))
        print("%-11s" % "" + "".join("%-22s" % r for r in rules))
        for m in P.MAIN:
            out = "%-11s" % m
            for r in rules:
                xs = acc.get((k, m, r), [])
                if not xs:
                    out += "%-22s" % "-"
                elif k == "net":
                    a = sum(x[1] for x in xs)
                    out += "%-22s" % ("%.4f/%.3f/%.0f" % (statistics.mean(x[0] for x in xs), sum(x[2] for x in xs) / a if a else 0, a / len(xs)))
                else:
                    out += "%-22s" % ("%.3f (%.3f)" % (statistics.mean(x[0] for x in xs), max(x[0] for x in xs)))
            print(out + " n=%d t_D.05=%.2f" % (len(acc.get((k, m, "C"), [])), statistics.median(x[3] for x in acc[(k, m, "D0.05")])) if (k, m, "C") in acc else out)


# so các cách đặt ngưỡng trên kết quả đã lưu: D gộp 5 phần; W tỉ lệ ở từng phần; K gộp các phần có cộng đồng được xét
# (K: không phần nào có thì không thêm gì; K_floor: dùng sàn)
def dev_choose():
    from bench import metrics
    inf = float("inf")

    def worst(top, part, a):
        cands = sorted({CAL.T_MIN} | {float(v) for v in top if np.isfinite(v) and v > CAL.T_MIN})
        return next((c for c in cands if max(float((top[part == k] >= c).mean()) for k in range(FOLDS)) <= a), inf)

    def kept(top, part, r, a, empty):
        use = [i["fold"] for i in r["folds"] if i["kept"] > 0]
        return pick(top[np.isin(part, use)], CAL.T_MIN, a) if use else empty
    al = (0.015, 0.02, 0.025)
    names = ["C", "D0.025", "W0.03", "W0.04"] + ["K%g" % a for a in al] + ["K0.02_floor"]
    print("%-18s" % "" + "".join("%-22s" % x for x in names))
    for k in KINDS:
        for m in P.MAIN:
            acc = {x: [] for x in names}
            for n in dev_nets():
                r = jobs.read_ok(dev_path(k, m, n))
                if not r:
                    continue
                top = np.array([-inf if v is None else v for v in r["tops"]["C"]])
                part = np.random.default_rng(SEED).permutation(r["n"]) % FOLDS
                th = {"C": inf if r["t_null"]["C"] is None else r["t_null"]["C"], "D0.025": pick(top, CAL.T_MIN, 0.025),
                      "W0.03": worst(top, part, 0.03), "W0.04": worst(top, part, 0.04),
                      "K0.02_floor": kept(top, part, r, 0.02, CAL.T_MIN)}
                th.update({"K%g" % a: kept(top, part, r, a, inf) for a in al})
                g, truth, _ = graph_of(k, DEV, n) if k == "net" else (None, None, None)
                cover = [set(c) for c in r["cover"]]
                for x in names:
                    adds = [(u, j) for u, j, v in r["cells"]["C"] if v >= th[x]]
                    if k == "net":
                        fin = [set(c) for c in cover]
                        for u, j in adds:
                            fin[j].add(u)
                        _, wrong = P.false_adds([set(c) for c in truth], cover, adds)
                        acc[x].append((metrics.evaluate(DEV, g, fin, truth)["onmi_mgh"], len(adds), wrong))
                    else:
                        F = set(r["F"])
                        acc[x].append((len({u for u, _ in adds if u in F}) / len(F), 0, 0))
            out = "%-12s%-6s" % (m, k)
            for x in names:
                v = acc[x]
                a = sum(y[1] for y in v)
                mean = statistics.mean(y[0] for y in v)
                out += "%-22s" % ("%.4f/%.3f/%.0f" % (mean, sum(y[2] for y in v) / a if a else 0, a / len(v)) if k == "net" else
                                  "%.3f (%.3f)" % (mean, max(y[0] for y in v)))
            print(out, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("dev",))
    ap.add_argument("cmd", choices=("run", "report", "choose"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    {"run": lambda: dev_run(a.workers), "report": dev_report, "choose": dev_choose}[a.cmd]()


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1:3] == ["one", "dev"]:
        dev_one(*sys.argv[3:])
    else:
        main()
