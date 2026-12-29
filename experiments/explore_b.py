# E35 (results/explore/PLAN_E35.md): độ nhạy theo số lần chạy lại B khi hiệu chỉnh ngưỡng.
# C: B null toàn phần (seed 31001, 31002, ...; B = 2 trùng E22). D: B = 5 × số lần chia phần (seed 51000, 51001, ...; B = 5 trùng E34).
#   python3 -m experiments.explore_b run | report
from __future__ import annotations

import argparse
import statistics
import sys

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import explore_calib as CAL, explore_final as FN, explore_fold as F, explore_layer as L, explore_post as P

OUT = S.RESULTS / "explore" / "b"
DS = "fresh2"
MAIN = L.MAIN
KINDS = ("net", "pn0.2")
NULLS = 50
PARTS = 10
B_C = (2, 5, 10, 20, 50)
B_D = (5, 10, 20, 50)
KEEP = 0.3
DRAWS = 200
DRAW_SEED = 35000


def path(kind, method, net_id):
    return OUT / "raw" / kind / method / ("%s.json" % net_id)


# như tập con của E33: bản lặp 1, o_n = 0 và (o_n, o_m) = (300, 2), năm ô (µt, µw)
def nets():
    return [d["net_id"] for d in datasets.list_networks(DS) if int(d["replicate"]) == 1 and
            (int(d["on"]), str(d["om"])) in ((0, ""), (300, "2"))]


def keep(x):
    return [float(v) for v in x if v >= KEEP]


def run_one(kind, net_id, method, nulls=NULLS, parts=PARTS, save=True):
    S.preload_native_libs()
    g, _, inF = FN.graph_of(kind, DS, net_id)
    cover = FN.stored_cover(DS, method, net_id) if kind == "net" else FN.detect(method, g)[0]
    sc = P.all_scores(g, cover)
    t0 = jobs.clock()
    full = []
    for b in range(nulls):
        h = CAL.null_of(g, CAL.CAL_SEEDS[0] + b)
        c, err = FN.detect(method, h)
        s = P.all_scores(h, c)
        full.append({"kept": len(s["keep"]) if s else 0, "tops": keep(s["C"].max(1)) if s else [], "detector_error": err})
    t_full = jobs.clock() - t0
    t0 = jobs.clock()
    n = g.number_of_nodes()
    folds = []
    for p in range(parts):
        seed = F.SEED + p
        part = np.random.default_rng(seed).permutation(n) % F.FOLDS
        tops, info = F.fold_tops(g, method, seed)
        folds.append([{"size": int((part == i["fold"]).sum()), "kept": i["kept"], "tops": keep(tops["C"][part == i["fold"]]),
                       "detector_error": i.get("detector_error")} for i in info])
    rec = {"status": "ok", "kind": kind, "dataset": DS, "net_id": net_id, "method": method, "n": n, "F": sorted(inF) if inF else None,
           "cover": [sorted(c) for c in cover], "cells": FN.cells(sc, "C"), "full": full, "folds": folds,
           "seconds": {"full": t_full, "folds": jobs.clock() - t0}}
    S.check_local_modules()
    if save:
        jobs.write_json(path(kind, method, net_id), rec)
        print("[DONE]", kind, net_id, method)
    return rec


# nhỏ nhất >= sàn để tỉ lệ số điểm >= t trên total đỉnh không quá alpha
def cut(tops, total, alpha):
    x = np.sort(np.array(tops, dtype=float))
    for c in [CAL.T_MIN] + [float(v) for v in np.unique(x) if v > CAL.T_MIN]:
        if (len(x) - np.searchsorted(x, c, "left")) / total <= alpha:
            return c
    return float("inf")


def t_full(r, idx):
    return cut([v for b in idx for v in r["full"][b]["tops"]], r["n"] * len(idx), CAL.ALPHA)


def t_fold(r, idx):
    use = [f for p in idx for f in r["folds"][p] if f["kept"] > 0]
    return cut([v for f in use for v in f["tops"]], sum(f["size"] for f in use), FN.ALPHA) if use else float("inf")


def run(a):
    todo = [(k, n, m) for k in KINDS for n in nets() for m in MAIN if not jobs.read_ok(path(k, m, n))]
    return jobs.run("experiments.explore_b", todo, workers=a.workers, name="explore_b", time_limit=43200,
                    on_fail=lambda j, rc, s: jobs.failure(path(j[0], j[2], j[1]), rc, s, 43200, net_id=j[1], method=j[2]),
                    log_of=lambda j: S.LOGS / "explore" / "b" / ("%s.log" % "_".join(j)))


def outcome(kind, r, t, truth, g):
    adds = [(u, j) for u, j, v in r["cells"] if v >= t]
    if kind != "net":
        inF = set(r["F"])
        return {"rate": len({u for u, _ in adds if u in inF}) / len(inF)}
    from bench import metrics
    cover = [set(c) for c in r["cover"]]
    fin = [set(c) for c in cover]
    for u, j in adds:
        fin[j].add(u)
    graded, wrong = P.false_adds([set(c) for c in truth], cover, adds) if adds else (0, 0)
    return {"onmi": metrics.evaluate(DS, g, fin, truth)["onmi_mgh"], "added": len(adds), "graded": graded, "wrong": wrong}


def report():
    rules = [("C", b, t_full, tuple(range(b)), NULLS, b) for b in B_C] + \
            [("D", b, t_fold, tuple(range(b // F.FOLDS)), PARTS, b // F.FOLDS) for b in B_D]
    res, spread = {}, {}
    for kind in KINDS:
        for m in MAIN:
            for n in nets():
                r = jobs.read_ok(path(kind, m, n))
                if not r:
                    continue
                g, truth, _ = FN.graph_of("net", DS, n) if kind == "net" else (None, None, None)
                memo = {}
                for name, b, fn, idx, total, k in rules:
                    t = fn(r, idx)
                    if t not in memo:
                        memo[t] = outcome(kind, r, t, truth, g)
                    res.setdefault((kind, m, name, b), []).append(dict(memo[t], t=t))
                    rng = np.random.default_rng([DRAW_SEED, b])
                    ts = [fn(r, tuple(rng.choice(total, k, replace=False))) for _ in range(DRAWS)] if k < total else [t]
                    fin = [x for x in ts if np.isfinite(x)]
                    spread.setdefault((kind, m, name, b), []).append(statistics.pstdev(fin) if len(fin) > 1 else 0.0)
    R = ["# E35: độ nhạy theo số lần chạy lại B", "", "Sinh bằng `python3 -m experiments.explore_b report`. Kế hoạch: `PLAN_E35.md`. "
         "fresh2, %d mạng × 6 thuật toán; mô tả." % len(nets()), ""]
    heads = ["%s B=%d" % (name, b) for name, b, *_ in rules]
    keys = [(name, b) for name, b, *_ in rules]
    mean = lambda xs: statistics.mean(xs) if xs else float("nan")

    def block(title, kind, cell):
        rows = [[m] + [cell(res[(kind, m, *k)], spread[(kind, m, *k)]) if (kind, m, *k) in res else "-" for k in keys] for m in MAIN]
        return ["## " + title, ""] + L._table(["Thuật toán"] + heads, rows) + [""]
    R += ["Đồ thị đủ: " + "; ".join("%s %s" % (k, ", ".join("%s %d" % (m, len(res.get((k, m, "C", 2), []))) for m in MAIN))
                                   for k in KINDS), ""]
    R += block("ONMI-MGH trung bình", "net", lambda v, s: "%.4f" % mean([x["onmi"] for x in v]))
    R += block("Mức thuộc thêm mỗi mạng / phần sai", "net", lambda v, s: "%.1f / %s" % (
        mean([x["added"] for x in v]), P.f(sum(x["wrong"] for x in v) / max(1, sum(x["graded"] for x in v)), 3)))
    R += block("Đỉnh null bị thêm, null một phần 20%: trung bình (lớn nhất)", "pn0.2", lambda v, s: "%.3f (%.3f)" % (
        mean([x["rate"] for x in v]), max(x["rate"] for x in v)))
    med = lambda v, s: "%.2f ± %.3f%s" % (statistics.median(x["t"] for x in v), mean(s), " / %d∞" % k if (
        k := sum(not np.isfinite(x["t"]) for x in v)) else "")
    R += block("Ngưỡng trên mạng gốc: trung vị ± độ lệch chuẩn khi chọn lại B lần chạy", "net", med)
    R += block("Ngưỡng trên null một phần: như trên", "pn0.2", med)
    R += ["## Theo tiêu chí của kế hoạch", ""]
    for name, b0, top in (("C", 2, 50), ("D", 5, 50)):
        d = {m: mean([x["onmi"] for x in res[("net", m, name, b0)]]) - mean([x["onmi"] for x in res[("net", m, name, top)]]) for m in MAIN}
        w = max(d, key=lambda m: abs(d[m]))
        flips = [m for m in MAIN if len({mean([x["rate"] for x in res[("pn0.2", m, name, b)]]) <= L.NULL_MAX
                                         for b in (B_C if name == "C" else B_D)}) > 1]
        over = [m for m in MAIN if mean([x["rate"] for x in res[("pn0.2", m, name, top)]]) > L.NULL_MAX]
        ok = abs(d[w]) < 0.005 and not flips
        R.append("- %s: hiệu ONMI giữa B = %d và B = 50 lớn nhất %+.4f (%s); đạt/không đạt 5%% đổi theo B: %s; vượt 5%% ở B = 50: %s → **%s**" % (
            name, b0, d[w], w, ", ".join(flips) or "không", ", ".join(over) or "không", "không nhạy theo B" if ok else "nhạy theo B"))
    (S.RESULTS / "explore" / "E35.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print("Đã ghi E35.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    run(a) if a.cmd == "run" else report()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "one":
        run_one(*sys.argv[2:])
    else:
        main()
