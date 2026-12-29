# E34 (results/explore/PLAN_E34.md): kiểm chứng quy tắc D, ngưỡng hiệu chỉnh bằng các đỉnh rút lại giữa cấu trúc thật.
#   python3 -m experiments.explore_final run <bộ ...>      chạy thuật toán, 5 phần rút lại, các đồ thị null
#   python3 -m experiments.explore_final score <bộ ...>    chấm, ghi results/explore/final/scores_<bộ>.csv
#   python3 -m experiments.explore_final report            ghi results/explore/E34.md
from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import settings as S
from bench import datasets, jobs, stats
from experiments import (explore_audit, explore_calib as CAL, explore_calib_bench as CB, explore_layer as L, explore_pnull as PN,
                         explore_post as P, explore_refine as RF)
from experiments.explore_fold import FOLDS, SEED, redraw

OUT = S.RESULTS / "explore" / "final"
MAIN = L.MAIN
ALPHA = 0.02
Q05 = 1.3010299956639813
# quy tắc hiệu chỉnh bằng phần rút lại: khóa điểm và sàn (sàn như E24)
KEYS = ("C", "FRAC_C", "PRAW_C")
KEEP = {"C": 0.3, "FRAC_C": 0.1, "PRAW_C": 0.5}
PRIMARY = ("fresh3", "ego_tw")
USED = ("nocd_fb", "fresh2", "test1", "test2")
SETS = PRIMARY + USED + (datasets.LARGE,)
KINDS = ("null", "pn0.2", "pn0.5")
NULL_SEED = 34000
# quy tắc trên phủ gốc; R và R_D: OSLOM tinh chỉnh, và lớp D áp lên phủ đã tinh chỉnh
RULES = ("E", "C", "D", "D_floor", "Q05", "FRAC_C", "FRAC_D", "PRAW_D", "LFM")
ADDERS = RULES + ("R_D",)
PUBLISHED = ("OSLOM_R", "CAS", "CAS_ADD")
Q = 0.05


def path(kind, ds, method, net_id):
    return OUT / "raw" / kind / ds / method / ("%s.json" % net_id)


def extra_nets(ds, kind):
    if ds == "fresh3":
        nets = datasets.list_networks(ds)
        if kind != "null":
            return [d["net_id"] for d in nets if int(d["replicate"]) == 1]
        return sorted(random.Random("e34-null").sample([d["net_id"] for d in nets], 12))
    if ds == "ego_tw" and kind != "pn0.5":
        return sorted(random.Random("e34-%s" % kind).sample([d["net_id"] for d in datasets.list_networks(ds)], 25))
    if ds == "nocd_fb" and kind == "pn0.2":
        return [d["net_id"] for d in datasets.list_networks(ds)]
    return []


def graph_of(kind, ds, net_id):
    import dotccm
    g0, truth = datasets.load(ds, net_id)
    g = dotccm.canonical_graph(g0)
    tr = [set(c) for c in truth]
    if kind == "net":
        return g, tr, None
    if kind == "null":
        h = CAL.null_of(g, [NULL_SEED, zlib.crc32(net_id.encode())])
        return h, [], set(h)
    frac = float(kind[2:])
    h, F = PN.partial_null(g, frac, np.random.default_rng([PN.SEED, zlib.crc32(net_id.encode()), int(frac * 100)]))
    return h, tr, F


def stored_cover(ds, method, net_id):
    if ds in L.SETS:
        return L.source(ds, method, net_id)
    r = jobs.read_ok(P.src_path(ds, method, net_id)) if ds in P.SETS else None
    return [set(c) for c in r["cover"]] if r else None


# ngưỡng của C và FRAC_C đã tính ở E23 (chỉ C), E24, E25 với cùng mã và seed; None nếu chưa có
def stored_null_thresholds(ds, method, net_id):
    inf = lambda r: float("inf") if r["threshold"] is None else r["threshold"]
    if ds in P.SETS:
        rs = {k: jobs.read_ok(P.path(ds, method, k, net_id)) for k in ("C", "FRAC_C")}
        return {k: inf(r) for k, r in rs.items()} if all(rs.values()) else None
    if ds in L.SETS:
        r = jobs.read_ok(CB.path(ds, method, net_id))
        return {"C": inf(r)} if r else None
    return None


def detect(method, g):
    try:
        return explore_audit.detect(method, g), None
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, e)


def refine(g, cover):
    cover = [c for c in cover if len(c) >= 2]
    return RF.oslom_refine(g, cover) if cover else []


# điểm lớn nhất của từng đỉnh rút lại, cho phủ của thuật toán (raw) và phủ đã tinh chỉnh (ref)
def fold_tops(g, method):
    nodes = sorted(g)
    n = len(nodes)
    rng = np.random.default_rng(SEED)
    part = rng.permutation(n) % FOLDS
    tops = {ch: {k: np.full(n, -np.inf) for k in KEYS} for ch in ("raw", "ref")}
    kept = {"raw": [], "ref": []}
    info = []
    for f in range(FOLDS):
        mask = part == f
        h = redraw(g, mask, rng)
        t0 = jobs.clock()
        cover, err = detect(method, h)
        rec = {"fold": f, "nodes": int(mask.sum()), "detect_seconds": jobs.clock() - t0, "detector_error": err}
        for ch, c in (("raw", cover), ("ref", refine(h, cover))):
            t0 = jobs.clock()
            sc = P.all_scores(h, c)
            if sc is not None:
                assert sc["nodes"] == nodes
                for k in KEYS:
                    tops[ch][k][mask] = sc[k].max(1)[mask]
            kept[ch].append(len(sc["keep"]) if sc else 0)
            rec[ch] = {"K": len(c), "kept": kept[ch][-1], "layer_seconds": jobs.clock() - t0}
        info.append(rec)
    return part, tops, kept, info


# ngưỡng nhỏ nhất >= sàn để tỉ lệ đỉnh rút lại có điểm >= ngưỡng không quá alpha, gộp các phần có ít nhất một cộng đồng được
# xét; không phần nào có thì không có căn cứ để thêm
def threshold(top, part, kept, floor, alpha=ALPHA, empty=float("inf")):
    use = [f for f in range(FOLDS) if kept[f] > 0]
    if not use:
        return empty
    x = top[np.isin(part, use)]
    for c in sorted({floor} | {float(v) for v in x if np.isfinite(v) and v > floor}):
        if float((x >= c).mean()) <= alpha:
            return c
    return float("inf")


def sparse(top, part, k):
    return sorted([[int(part[i]), float(top[i])] for i in np.nonzero(top >= KEEP[k])[0]])


def cells(sc, k):
    if sc is None:
        return []
    return [[sc["nodes"][i], sc["keep"][j], float(sc[k][i, j])] for i, j in zip(*np.nonzero(sc[k] >= KEEP[k]))]


def fin_num(x):
    return float(x) if np.isfinite(x) else None


def count_up(before, after, F):
    c = lambda cs: {u: sum(u in x for x in cs) for u in F}
    b, a = c(before), c(after)
    return sum(a[u] > b[u] for u in F) / len(F)


def run_one(kind, ds, net_id, method):
    S.preload_native_libs()
    g, truth, F = graph_of(kind, ds, net_id)
    t0 = jobs.clock()
    cover = stored_cover(ds, method, net_id) if kind == "net" else None
    err = None
    if cover is None:
        cover, err = detect(method, g)
    t_detect = jobs.clock() - t0
    if err and kind == "net":
        raise RuntimeError(err)
    ref = refine(g, cover)
    t0 = jobs.clock()
    sc = {"raw": P.all_scores(g, cover), "ref": P.all_scores(g, ref)}
    t_layer = jobs.clock() - t0
    t0 = jobs.clock()
    part, tops, kept, info = fold_tops(g, method)
    t_fold = jobs.clock() - t0
    th = stored_null_thresholds(ds, method, net_id) if kind == "net" else None
    stored = th is not None
    if th is None:
        th = {k: v for k, v in P.calibrate(g, method)[0].items() if k in ("C", "FRAC_C")}
    fl = P.floors()
    inf = float("inf")
    rules = {"E": ("raw", "C", CAL.T_MIN), "C": ("raw", "C", th["C"]), "Q05": ("raw", "C", Q05), "LFM": ("raw", "LFM", 0.5),
             "D": ("raw", "C", threshold(tops["raw"]["C"], part, kept["raw"], fl["C"])),
             "D_floor": ("raw", "C", threshold(tops["raw"]["C"], part, kept["raw"], fl["C"], empty=fl["C"])),
             "FRAC_D": ("raw", "FRAC_C", threshold(tops["raw"]["FRAC_C"], part, kept["raw"], fl["FRAC_C"])),
             "PRAW_D": ("raw", "PRAW_C", threshold(tops["raw"]["PRAW_C"], part, kept["raw"], fl["PRAW_C"])),
             "R_D": ("ref", "C", threshold(tops["ref"]["C"], part, kept["ref"], fl["C"]))}
    if "FRAC_C" in th:
        rules["FRAC_C"] = ("raw", "FRAC_C", th["FRAC_C"])
    rec = {"status": "ok", "kind": kind, "dataset": ds, "net_id": net_id, "method": method, "n": g.number_of_nodes(),
           "cover": [sorted(c) for c in cover], "ref": [sorted(c) for c in ref], "detector_error": err, "alpha": ALPHA,
           "kept": {ch: len(s["keep"]) if s else 0 for ch, s in sc.items()}, "kept_folds": kept, "folds": info,
           "fold_sizes": [int((part == f).sum()) for f in range(FOLDS)], "null_threshold_stored": stored,
           "tops": {ch: {k: sparse(tops[ch][k], part, k) for k in (("C", "FRAC_C") if ch == "raw" else ("C",))} for ch in tops},
           "cells": {ch: cells(sc[ch], "C") for ch in sc}, "thresholds": {}, "adds": {},
           "seconds": {"detect": None if kind == "net" and stored else t_detect, "layer": t_layer, "folds": t_fold}}
    if F is not None and kind != "null":
        rec["F"] = sorted(F)
    outside = [c - F for c in truth] if F is not None else truth
    rates = {}
    for name, (ch, key, t) in rules.items():
        base = cover if ch == "raw" else ref
        s = sc[ch]
        adds = [] if s is None or not np.isfinite(t) else [(s["nodes"][i], s["keep"][j]) for i, j in zip(*np.nonzero(s[key] >= t))]
        rec["thresholds"][name] = fin_num(t)
        rec["adds"][name] = [list(a) for a in adds]
        if F is not None:
            out = [(u, j) for u, j in adds if u not in F]
            graded, wrong = P.false_adds(outside, [c - F for c in base], out) if kind != "null" else (0, 0)
            rates[name] = {"F_nodes": len({u for u, _ in adds if u in F}) / len(F), "F_added": len(adds) - len(out),
                           "out_added": len(out), "out_graded": graded, "out_false": wrong}
    if F is not None:
        tau = jobs.read_ok(RF.TAU_FILE)
        if cover:
            tab = RF.nief(g, cover)
            c1 = RF.cas(g, cover, tau["CAS"], tab)
            c2 = [a | b for a, b in zip(cover, RF.cas(g, cover, tau["CAS_ADD"], tab))]
        for name, fin in (("OSLOM_R", ref), ("CAS", c1 if cover else []), ("CAS_ADD", c2 if cover else [])):
            rates[name] = {"F_nodes": count_up(cover, fin, F)}
        rec["rates"] = rates
    S.check_local_modules()
    jobs.write_json(path(kind, ds, method, net_id), rec)
    print("[DONE]", kind, ds, net_id, method, " ".join("%s %s/%d" % (k, "inf" if v is None else "%.3f" % v, len(rec["adds"][k]))
                                                       for k, v in rec["thresholds"].items()))


def todo_of(ds):
    out = [("net", ds, d["net_id"], m) for d in datasets.list_networks(ds) for m in MAIN]
    out += [(k, ds, n, m) for k in KINDS for n in extra_nets(ds, k) for m in MAIN]
    if ds in L.SETS:
        out = [j for j in out if j[0] != "net" or L.source(ds, j[3], j[2]) is not None]
    return [j for j in out if not jobs.read_ok(path(j[0], j[1], j[3], j[2]))]


def run(a):
    for ds in a.sets:
        jobs.run("experiments.explore_final", todo_of(ds), workers=a.workers, name="explore_final_%s" % ds, time_limit=a.time_limit,
                 on_fail=lambda j, rc, s: jobs.failure(path(j[0], j[1], j[3], j[2]), rc, s, a.time_limit, kind=j[0], dataset=j[1],
                                                      net_id=j[2], method=j[3]),
                 log_of=lambda j: S.LOGS / "explore" / "final" / ("%s.log" % "_".join(j)))


# ----- chấm -----
def final_covers(g, rec):
    cover, ref = [set(c) for c in rec["cover"]], [set(c) for c in rec["ref"]]
    out = {"base": cover, "OSLOM_R": ref}
    for name, adds in rec["adds"].items():
        fin = [set(c) for c in (ref if name == "R_D" else cover)]
        for u, j in adds:
            fin[j].add(u)
        out[name] = fin
    tau = jobs.read_ok(RF.TAU_FILE)
    tab = RF.nief(g, cover)
    out["CAS"] = [c for c in RF.cas(g, cover, tau["CAS"], tab) if c]
    out["CAS_ADD"] = [a | b for a, b in zip(cover, RF.cas(g, cover, tau["CAS_ADD"], tab))]
    return out


def _score(job):
    import dotccm
    from bench import metrics
    ds, n, m = job
    S.preload_native_libs()
    rec = jobs.read_ok(path("net", ds, m, n))
    if not rec:
        return []
    g0, truth = datasets.load(ds, n)
    g = dotccm.canonical_graph(g0)
    tr = [set(c) for c in truth]
    real = ds in datasets.REAL
    key = "labeled_onmi_mgh" if real else "onmi_mgh"
    rows, seen = [], {}
    for rule, cover in final_covers(g, rec).items():
        row = {"dataset": ds, "method": m, "rule": rule, "net_id": n, "K": len(cover)}
        sig = frozenset((i, frozenset(c)) for i, c in enumerate(cover))
        if sig not in seen:
            if not cover:
                seen[sig] = dict(onmi=0.0, onmi_single=0.0, omega=0.0, f1=0.0, onf1=0.0, coverage=0.0, memberships=0.0)
            else:
                inside = set().union(*cover)
                s = metrics.evaluate(ds, g, cover, truth)
                one = metrics.evaluate(ds, g, cover + [{u} for u in g if u not in inside], truth) if len(inside) < len(g) else s
                pre = "labeled_" if real else ""
                seen[sig] = dict(onmi=s.get(key, 0.0), onmi_single=one.get(key, 0.0), omega=s.get(pre + "omega", 0.0),
                                 f1=s.get(pre + "f1", 0.0), onf1=s.get(pre + "onf1", 0.0), coverage=len(inside) / len(g),
                                 memberships=sum(map(len, cover)) / len(g))
        row.update(seen[sig])
        if rule in rec["adds"]:
            base = [set(c) for c in (rec["ref"] if rule == "R_D" else rec["cover"])]
            graded, wrong = P.false_adds(tr, base, rec["adds"][rule]) if rec["adds"][rule] else (0, 0)
            row.update(threshold=rec["thresholds"][rule], added=len(rec["adds"][rule]), graded=graded, false_adds=wrong)
        rows.append(row)
    return rows


def scores_path(ds):
    return OUT / ("scores_%s.csv" % ds)


def score(a):
    for ds in a.sets:
        js = [(ds, d["net_id"], m) for d in datasets.list_networks(ds) for m in MAIN]
        with ProcessPoolExecutor(a.workers) as pool:
            rows = [r for x in pool.map(_score, js) for r in x]
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols]
        with scores_path(ds).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print("Đã ghi %s: %d dòng" % (ds, len(rows)), flush=True)


def load(ds):
    with scores_path(ds).open(encoding="utf-8") as fh:
        return {(r["method"], r["rule"], r["net_id"]): r for r in csv.DictReader(fh)}


# BM1: trung bình ba chế độ trọng số của một tô-pô, như bài
def unit(ds):
    return L.topo(ds) if ds == "test1" else {d["net_id"]: d["net_id"] for d in datasets.list_networks(ds)}


def pair(tab, ds, m, a, b, k="onmi"):
    vals = {}
    for n, u in unit(ds).items():
        x, y = tab.get((m, a, n)), tab.get((m, b, n))
        if x and y and L._num(x[k]) is not None and L._num(y[k]) is not None:
            vals.setdefault(u, []).append((L._num(x[k]), L._num(y[k])))
    if not vals:
        return None
    res = stats.paired(vals)
    res["ci"] = L.boot_ci([statistics.mean(a_ - b_ for a_, b_ in v) for v in vals.values()])
    return res


def tests(tab, ds, pairs, k="onmi"):
    res = {(m, a, b): pair(tab, ds, m, a, b, k) for a, b in pairs for m in MAIN}
    ok = [key for key, v in res.items() if v]
    for key, p in zip(ok, L.bh([res[key]["p"] for key in ok])):
        v = res[key]
        v["p_bh"] = p
        v["class"] = "hơn" if v["diff"] > 0 and p <= Q else "kém" if v["diff"] < 0 and p <= Q else "không khác"
    return res


def mean_of(tab, ds, m, rule, k="onmi"):
    by = {}
    for n, u in unit(ds).items():
        r = tab.get((m, rule, n))
        if r and L._num(r[k]) is not None:
            by.setdefault(u, []).append(L._num(r[k]))
    return statistics.mean(statistics.mean(v) for v in by.values()) if by else None


def rates(ds, kind, m, rule, k="F_nodes"):
    rs = [jobs.read_ok(path(kind, ds, m, n)) for n in extra_nets(ds, kind)]
    return [r["rates"][rule][k] for r in rs if r and rule in r["rates"]]


f = P.f


def table_means(tab, ds, rules, k="onmi"):
    vals = {r: [mean_of(tab, ds, m, r, k) for m in MAIN] for r in rules}
    rows = [[m] + [f(vals[r][i]) for r in rules] for i, m in enumerate(MAIN)]
    rows.append(["trung bình"] + [f(statistics.mean(v)) if None not in v else "-" for v in vals.values()])
    return L._table(["Thuật toán"] + list(rules), rows)


def table_tests(res):
    rows = []
    for (m, a, b), v in res.items():
        rows.append([m, "%s − %s" % (a, b)] + (["-"] * 7 if not v else [
            "%+.4f" % v["diff"], "[%+.4f; %+.4f]" % v["ci"], "%d/%d/%d" % (v["win"], v["lose"], v["tie"]), stats.fp(v["p"]),
            stats.fp(v["p_bh"]), v["class"], v["n"]]))
    return L._table(["Thuật toán", "so sánh", "hiệu", "CI 95%", "hơn/kém/bằng", "p", "p_BH", "kết luận", "mạng"], rows)


def table_adds(tab, ds, rules):
    rows = []
    for m in MAIN:
        row = [m]
        for r in rules:
            rs = [x for (mm, rr, _), x in tab.items() if mm == m and rr == r]
            if not rs:
                row.append("-")
                continue
            g = sum(int(x["graded"]) for x in rs)
            w = sum(int(x["false_adds"]) for x in rs)
            none = sum(x["threshold"] == "" for x in rs)
            row.append("%.1f / %s%s" % (statistics.mean(int(x["added"]) for x in rs), f(w / g, 3) if g else "-",
                                        " / %d∞" % none if none else ""))
        rows.append(row)
    return L._table(["Thuật toán"] + list(rules), rows)


def table_rates(ds, kind, rules):
    rows = []
    for m in MAIN:
        row = [m, len(rates(ds, kind, m, "D"))]
        for r in rules:
            x = rates(ds, kind, m, r)
            row.append("%s (%s)" % (f(statistics.mean(x), 3), f(max(x), 3)) if x else "-")
        rows.append(row)
    return L._table(["Thuật toán", "đồ thị"] + list(rules), rows)


def verdict(res, a, b):
    cls = [res[(m, a, b)]["class"] if res.get((m, a, b)) else "thiếu" for m in MAIN]
    return cls.count("hơn"), cls.count("kém"), cls.count("thiếu")


def report():
    L.BOOT_SEED = 2034
    allr = ("base",) + RULES + ("OSLOM_R", "R_D", "CAS", "CAS_ADD")
    R = ["# E34: kiểm chứng quy tắc D (ngưỡng hiệu chỉnh bằng các đỉnh rút lại)", "",
         "Sinh bằng `python3 -m experiments.explore_final report`. Kế hoạch: `PLAN_E34.md`. ONMI-MGH, quy ước drop; mạng thật chấm "
         "trên các đỉnh có nhãn. Trong ô null: trung bình (lớn nhất) tỉ lệ đỉnh null bị thêm.", ""]
    for ds in SETS:
        if not scores_path(ds).exists():
            continue
        tab = load(ds)
        R += ["## %s%s" % (datasets.LABEL[ds], "" if ds in PRIMARY else " (đã dùng, mô tả)"), ""]
        miss = {m: sum((m, "base", d["net_id"]) not in tab for d in datasets.list_networks(ds)) for m in MAIN}
        R += ["Mạng thiếu: " + ", ".join("%s %d" % kv for kv in miss.items()), ""]
        R += ["### ONMI-MGH trung bình", ""] + table_means(tab, ds, allr) + [""]
        R += ["### Mức thuộc thêm mỗi mạng / phần sai / số mạng không có ngưỡng", ""] + table_adds(tab, ds, ADDERS) + [""]
        for kind in KINDS:
            if extra_nets(ds, kind):
                R += ["### Đỉnh null bị thêm, %s" % kind, ""] + table_rates(ds, kind, ADDERS + PUBLISHED) + [""]
        h1 = tests(tab, ds, [("D", "base")])
        h3 = tests(tab, ds, [("D", "FRAC_D"), ("D", "LFM")])
        h4 = tests(tab, ds, [("D", "OSLOM_R"), ("D", "CAS"), ("D", "CAS_ADD")])
        h5 = tests(tab, ds, [("R_D", "OSLOM_R")])
        de = tests(tab, ds, [("D", "C"), ("D", "PRAW_D"), ("D", "Q05"), ("R_D", "D")])
        for name, res in (("H1: D so với phủ gốc (BH trên 6)", h1), ("H3: D so với cách đơn giản (BH trên 12)", h3),
                          ("H4: D so với cách đã công bố (BH trên 18)", h4), ("H5: lớp D sau OSLOM tinh chỉnh (BH trên 6)", h5),
                          ("Mô tả: D so với C, PRAW_D, Q05; R_D so với D", de)):
            R += ["### %s" % name, ""] + table_tests(res) + [""]
        R += ["### H1 và H5 với quy ước singletons", ""]
        R += table_tests({**tests(tab, ds, [("D", "base")], "onmi_single"), **tests(tab, ds, [("R_D", "OSLOM_R")], "onmi_single")}) + [""]
        R += ["### Kết luận theo tiêu chí", ""]
        for name, res, a, b in (("H1", h1, "D", "base"), ("H3 FRAC_D", h3, "D", "FRAC_D"), ("H3 LFM", h3, "D", "LFM"),
                                ("H4 OSLOM_R", h4, "D", "OSLOM_R"), ("H4 CAS", h4, "D", "CAS"), ("H4 CAS_ADD", h4, "D", "CAS_ADD"),
                                ("H5", h5, "R_D", "OSLOM_R")):
            up, down, no = verdict(res, a, b)
            R.append("- %s (%s − %s): hơn %d/6, kém %d/6, thiếu %d → **%s**" % (name, a, b, up, down, no,
                                                                             "đạt" if up >= 3 and not down and not no else "không đạt"))
        for kind in KINDS:
            if not extra_nets(ds, kind):
                continue
            for r in ("D", "R_D"):
                bad = [m for m in MAIN if not (x := rates(ds, kind, m, r)) or not statistics.mean(x) <= L.NULL_MAX]
                R.append("- H2 %s, %s: **%s**%s" % (kind, r, "không đạt" if bad else "đạt", " (%s)" % ", ".join(bad) if bad else ""))
        R.append("")
    (S.RESULTS / "explore" / "E34.md").write_text("\n".join(R), encoding="utf-8")
    print("Đã ghi E34.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "report"))
    ap.add_argument("sets", nargs="*", metavar="bộ", help=", ".join(SETS))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--time-limit", type=int, default=21600)
    a = ap.parse_args(argv)
    if set(a.sets) - set(SETS):
        ap.error("bộ không có: " + ", ".join(sorted(set(a.sets) - set(SETS))))
    {"run": lambda: run(a), "score": lambda: score(a), "report": report}[a.cmd]()


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "one":
        run_one(*sys.argv[2:])
    else:
        main()
