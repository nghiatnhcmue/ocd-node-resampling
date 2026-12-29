# Gói 1 (results/q1/PLAN_G1.md): DOT-CCM trên 100 mạng fresh3 và 62 đồ thị null của E34, bốn cấu hình P1, FULL, P1_NR, FULL_NR.
#   python3 -m experiments.q1_dotccm check     cây của bộ OT nhanh trùng cây POT trên 5 mạng
#   python3 -m experiments.q1_dotccm run
#   python3 -m experiments.q1_dotccm timing    một luồng, 10 mạng của idle_timing, chỉ chạy khi máy rảnh
#   python3 -m experiments.q1_dotccm score | report
from __future__ import annotations

import settings as S

import argparse
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bench import jobs
from experiments import explore_final as FN, explore_post as P, q1_common as Q

OUT = Q.OUT / "raw" / "g1"
SCORES = Q.OUT / "scores_g1.csv"
CONFIGS = ("P1", "FULL", "P1_NR", "FULL_NR")
NAME = {"P1": "Pha I", "FULL": "đầy đủ", "P1_NR": "Pha I + NR", "FULL_NR": "đầy đủ + NR"}
BASES = ("P1", "FULL")
CHECKS = 5


def path(kind, net_id):
    return OUT / kind / ("%s.json" % net_id)


def config(engine="fast"):
    import dotccm
    return dict(dotccm.load_config(), ot_engine=engine)


# phủ Pha I và phủ đầy đủ (cùng chỉ số cộng đồng), cấu hình v3 của bài, cây dựng bằng bộ OT nhanh
def dot(g, cfg):
    import dotccm
    t0 = jobs.clock()
    prof, _, tree, _ = dotccm.phase_one(g, cfg)
    _, cover, cores = dotccm.phase_one_cover(g, prof, tree, cfg)
    t1 = jobs.clock()
    full, adds, _, _ = dotccm.phase_two(g, cover, cores, cfg)
    return {"P1": [set(c) for c in cover], "FULL": [set(c) for c in full]}, [(int(u), int(j)) for u, j in adds], t1 - t0, jobs.clock() - t1


def multi(cover, F):
    return sum(sum(u in c for c in cover) >= 2 for u in F) / len(F)


def run_one(kind, net_id):
    S.preload_native_libs()
    g, truth, F = FN.graph_of(kind, Q.DS, net_id)
    cfg = config()
    covers, p2, t_one, t_two = dot(g, cfg)
    sec = {"phase1": t_one, "phase2": t_two, "folds": []}
    base, runs = {}, {b: [] for b in BASES}
    for b in BASES:
        t0 = jobs.clock()
        base[b] = Q.fast_scores(g, covers[b])
        sec["score_" + b] = jobs.clock() - t0
    for mask, h in Q.fold_graphs(g):
        fc, _, a, z = dot(h, cfg)
        row = {"phase1": a, "phase2": z}
        for b in BASES:
            t0 = jobs.clock()
            sc = Q.fast_scores(h, fc[b], rows=mask)
            row["score_" + b] = jobs.clock() - t0
            runs[b].append({"size": int(mask.sum()), "kept": len(sc["keep"]) if sc else 0, "K": len(fc[b]), "tops": Q.tops_of(sc, mask)})
        sec["folds"].append(row)
    th = {b: Q.threshold(runs[b], FN.ALPHA, "drop") for b in BASES}
    nr = {b: Q.adds_at(base[b], th[b]) for b in BASES}
    rec = {"status": "ok", "kind": kind, "dataset": Q.DS, "net_id": net_id, "n": g.number_of_nodes(), "alpha": FN.ALPHA,
           "cover": [sorted(c) for c in covers["P1"]], "phase2_adds": p2, "nr_adds": nr, "threshold": {b: Q.fin(t) for b, t in th.items()},
           "kept": {b: len(base[b]["keep"]) if base[b] else 0 for b in BASES}, "runs": runs,
           "cells": {b: FN.cells(base[b], "C") for b in BASES}, "seconds": sec}
    if F is not None:
        fins = {"P1": covers["P1"], "FULL": covers["FULL"], "P1_NR": Q.with_adds(covers["P1"], nr["P1"]),
                "FULL_NR": Q.with_adds(covers["FULL"], nr["FULL"])}
        step = {"FULL": p2, "P1_NR": nr["P1"], "FULL_NR": nr["FULL"]}
        rec["rates"] = {c: {"add": FN.count_up(covers["P1"], x, F), "multi": multi(x, F),
                            "step": len({u for u, _ in step[c] if u in F}) / len(F) if c in step else 0.0} for c, x in fins.items()}
    S.check_local_modules()
    jobs.write_json(path(kind, net_id), rec)
    print("[DONE]", kind, net_id, "K", len(covers["P1"]), "pha 2", len(p2), "NR", {b: len(nr[b]) for b in BASES}, th, flush=True)


def run(a):
    todo = [j for j in Q.graphs() if not jobs.read_ok(path(*j))]
    jobs.run("experiments.q1_dotccm", todo, workers=a.workers, name="q1_g1", time_limit=Q.TIME_LIMIT,
             on_fail=lambda j, rc, s: jobs.failure(path(*j), rc, s, Q.TIME_LIMIT, kind=j[0], net_id=j[1]),
             log_of=lambda j: S.LOGS / "q1" / "g1" / ("%s.log" % "_".join(j)))


# ---------------------------------------------------------------- cây nhanh trùng cây POT
def check_nets():
    by = {}
    for n, r in sorted(Q.regime().items()):
        by.setdefault(r, []).append(n)
    return [v[k * 4] for k, v in enumerate(by[r] for r in sorted(by))][:CHECKS]


def check_path(net_id):
    return OUT / "check" / ("%s.json" % net_id)


def check_one(net_id):
    S.preload_native_libs()
    import dotccm
    g = FN.graph_of("net", Q.DS, net_id)[0]
    trees, sec = {}, {}
    for e in ("fast", "pot"):
        t0 = jobs.clock()
        trees[e] = [[int(x), int(y), float(z)] for x, y, z in dotccm.phase_one(g, config(e) if e == "fast" else dotccm.load_config())[2].merges]
        sec[e] = jobs.clock() - t0
    jobs.write_json(check_path(net_id), {"status": "ok", "net_id": net_id, "identical": trees["fast"] == trees["pot"],
                                         "merges": len(trees["pot"]), "seconds": sec})
    print("[CHECK]", net_id, trees["fast"] == trees["pot"], sec, flush=True)


def check(a):
    todo = [("check", n) for n in check_nets() if not jobs.read_ok(check_path(n))]
    jobs.run("experiments.q1_dotccm", todo, workers=a.workers, name="q1_g1_check", time_limit=Q.TIME_LIMIT,
             log_of=lambda j: S.LOGS / "q1" / "g1" / ("%s.log" % "_".join(j)))
    rs = [jobs.read_ok(check_path(n)) for n in check_nets()]
    print("cây trùng: %d/%d" % (sum(bool(r) and r["identical"] for r in rs), len(rs)))
    if not all(r and r["identical"] for r in rs):
        raise SystemExit("cây của bộ OT nhanh KHÔNG trùng POT: dừng gói 1")


# ---------------------------------------------------------------- thời gian, một luồng
def timing_path(net_id):
    return OUT / "timing" / ("%s.json" % net_id)


# như idle_timing: mỗi lượt chấm dùng explore_post.all_scores trên mọi hàng, để so được với số của 6 thuật toán
def timing(a):
    from experiments import idle_timing as HT
    S.preload_native_libs()
    cfg = config()
    for net_id in HT.select_nets(Q.DS):
        if jobs.read_ok(timing_path(net_id)):
            continue
        g = FN.graph_of("net", Q.DS, net_id)[0]
        covers, _, one, two = dot(g, cfg)
        rec = {"status": "ok", "net_id": net_id, "phase1": one, "phase2": two, "score": {}, "folds": []}
        for b in BASES:
            t0 = jobs.clock()
            P.all_scores(g, covers[b])
            rec["score"][b] = jobs.clock() - t0
        t0 = jobs.clock()
        for _, h in Q.fold_graphs(g):
            draw = jobs.clock() - t0
            fc, _, x, y = dot(h, cfg)
            row = {"redraw": draw, "phase1": x, "phase2": y, "score": {}}
            for b in BASES:
                t0 = jobs.clock()
                P.all_scores(h, fc[b])
                row["score"][b] = jobs.clock() - t0
            rec["folds"].append(row)
            t0 = jobs.clock()
        jobs.write_json(timing_path(net_id), rec)
        print("[TIME]", net_id, {c: round(v, 1) for c, v in totals(rec).items()}, flush=True)


def totals(r):
    out = {"P1": r["phase1"], "FULL": r["phase1"] + r["phase2"]}
    for b in BASES:
        fold = sum(x["redraw"] + x["phase1"] + (x["phase2"] if b == "FULL" else 0) + x["score"][b] for x in r["folds"])
        out[b + "_NR"] = out[b] + r["score"][b] + fold
    return out


# ---------------------------------------------------------------- chấm
def _score(net_id):
    from experiments import q2_supplement as Q2
    S.preload_native_libs()
    rec = jobs.read_ok(path("net", net_id))
    if not rec:
        return []
    g, truth, _ = FN.graph_of("net", Q.DS, net_id)
    p1 = [set(c) for c in rec["cover"]]
    full = Q.with_adds(p1, rec["phase2_adds"])
    parts = {"P1": (p1, p1, []), "FULL": (full, p1, rec["phase2_adds"]),
             "P1_NR": (Q.with_adds(p1, rec["nr_adds"]["P1"]), p1, rec["nr_adds"]["P1"]),
             "FULL_NR": (Q.with_adds(full, rec["nr_adds"]["FULL"]), full, rec["nr_adds"]["FULL"])}
    rows = []
    for c, (cover, base, adds) in parts.items():
        s = Q2.evaluate_cover(Q.DS, g, cover, truth)
        graded, wrong = P.false_adds(truth, base, adds) if adds else (0, 0)
        every = adds + rec["phase2_adds"] if c == "FULL_NR" else adds
        ga, wa = P.false_adds(truth, p1, every) if every else (0, 0)
        rows.append({"net_id": net_id, "config": c, **s, "K": len(cover), "added": len(adds), "graded": graded, "false_adds": wrong,
                     "added_total": len(every), "graded_total": ga, "false_total": wa,
                     "threshold": rec["threshold"].get(c[:-3]) if c.endswith("_NR") else None})
    return rows


def score(a):
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for x in pool.map(_score, Q.nets()) for r in x]
    Q.write_csv(SCORES, rows)
    print("Đã chấm gói 1: %d dòng" % len(rows), flush=True)


# ---------------------------------------------------------------- báo cáo
A_PAIRS = (("FULL", "P1"), ("P1_NR", "P1"), ("FULL_NR", "FULL"), ("P1_NR", "FULL"))
WHO = {"oslom": "OSLOM", "clusterone": "ClusterONE", "infomap": "Infomap", "slpa": "SLPA", "bigclam": "BigCLAM", "danmf": "DANMF"}


def fdp(rows, wrong="false_adds", graded="graded"):
    g = sum(int(r[graded] or 0) for r in rows)
    return sum(int(r[wrong] or 0) for r in rows) / g if g else None


def report(a):
    rows = Q.read_csv(SCORES)
    val = {(c, k): {r["net_id"]: Q.num(r[k]) for r in rows if r["config"] == c} for c in CONFIGS for k in Q.METRICS}
    e34 = Q.load_scores_e34()
    other = {(m, r, k): {n: Q.num(x[k]) for (mm, rr, n), x in e34.items() if mm == m and rr == r}
             for m in Q.MAIN for r in ("base", "D") for k in Q.METRICS}
    J = {"scores": {}, "far": {}, "tests": {}, "timing": {}}
    done = {k: sum(bool(jobs.read_ok(path(k, n))) for kk, n in Q.graphs() if kk == k) for k in ("net",) + Q.KINDS}
    R = ["# Gói 1: DOT-CCM trên fresh3", "", "Sinh bằng `python3 -m experiments.q1_dotccm report`. Kế hoạch: `PLAN_G1.md`. NR là quy tắc D của "
         "E34 (5 phần, α = 0,02, sàn 0,5), không đổi. Cấu hình DOT-CCM là v3 của bài.", "",
         "Việc xong: " + ", ".join("%s %d/%d" % (k, v, sum(kk == k for kk, _ in Q.graphs())) for k, v in done.items()), ""]
    ck = [jobs.read_ok(check_path(n)) for n in check_nets()]
    R += ["Cây của bộ OT nhanh trùng cây POT: %d/%d mạng kiểm tra." % (sum(bool(r) and r["identical"] for r in ck), len(ck)), ""]
    R += ["## Điểm trung bình trên 100 mạng", "", "ONF1 trên 80 mạng có chồng lấn. FDP: phần sai trong các mức thuộc được thêm, gộp mọi mạng; "
          "cột tổng so với phủ Pha I. Dòng của 6 thuật toán lấy từ E34.", ""]
    body = []
    for c in CONFIGS:
        rs = [r for r in rows if r["config"] == c]
        v = [Q.mean(val[c, k].values()) for k in Q.METRICS]
        J["scores"][c] = dict(zip(Q.METRICS, v), fdp=fdp(rs), fdp_total=fdp(rs, "false_total", "graded_total"),
                              added=Q.mean(float(r["added"]) for r in rs))
        body.append(["**DOT-CCM, %s**" % NAME[c]] + [Q.f(x) for x in v] + [Q.f(J["scores"][c]["fdp"], 3), Q.f(J["scores"][c]["fdp_total"], 3),
                                                                        Q.f(J["scores"][c]["added"], 1)])
    for m in Q.MAIN:
        for r, tag in (("base", ""), ("D", " + NR")):
            v = [Q.mean(other[m, r, k].values()) for k in Q.METRICS]
            rs = [x for (mm, rr, _), x in e34.items() if mm == m and rr == r]
            z = fdp(rs) if r == "D" else None
            J["scores"][m + tag] = dict(zip(Q.METRICS, v), fdp=z)
            body.append([WHO[m] + tag] + [Q.f(x) for x in v] + [Q.f(z, 3), Q.f(z, 3), Q.f(Q.mean(float(x["added"]) for x in rs), 1) if z is not None else "-"])
    R += Q.table(["cấu hình", "ONMI", "Omega", "ONF1", "Avg F1", "FDP bước", "FDP tổng", "thêm/mạng"], body) + [""]
    R += ["## Kiểm định cặp, họ A: bốn cấu hình với nhau", "", "Wilcoxon hai phía theo mạng, BH trong từng độ đo (4 phép).", ""]
    for k in Q.METRICS:
        res = Q.family({(NAME[x] + " − " + NAME[y],): Q.pair(val[x, k], val[y, k]) for x, y in A_PAIRS})
        J["tests"]["A_" + k] = {a_[0]: v for a_, v in res.items()}
        R += ["### " + Q.LABEL[k], ""] + Q.test_table(res, ())+ [""]
    R += ["## Kiểm định cặp, họ B: DOT-CCM so với 6 thuật toán", "", "BH trong từng độ đo (12 phép).", ""]
    for k in Q.METRICS:
        res = {("đầy đủ − " + WHO[m],): Q.pair(val["FULL", k], other[m, "base", k]) for m in Q.MAIN}
        res.update({("Pha I + NR − " + WHO[m] + " + NR",): Q.pair(val["P1_NR", k], other[m, "D", k]) for m in Q.MAIN})
        Q.family(res)
        J["tests"]["B_" + k] = {a_[0]: v for a_, v in res.items()}
        R += ["### " + Q.LABEL[k], ""] + Q.test_table(res, ()) + [""]
    R += ["## FAR trên đỉnh null: trung bình (lớn nhất) theo đồ thị", "", "`thêm`: đỉnh null có nhiều mức thuộc hơn trong phủ Pha I. `bước NR`: đỉnh null "
          "được chính NR thêm. `≥ 2`: đỉnh null thuộc từ hai cộng đồng trở lên (tính được cho cả Pha I).", ""]
    cell = lambda x: "%.3f (%.3f)" % (statistics.mean(x), max(x)) if x else "-"
    body = []
    for kind in Q.KINDS:
        rs = [r for k, n in Q.graphs() if k == kind and (r := jobs.read_ok(path(k, n)))]
        for c in CONFIGS:
            d = {t: [r["rates"][c][t] for r in rs] for t in ("add", "step", "multi")}
            J["far"]["%s|%s" % (kind, c)] = {t: {"mean": statistics.mean(x), "max": max(x), "n": len(x)} for t, x in d.items() if x}
            body.append([kind, NAME[c], len(rs)] + [cell(d["add"]), cell(d["step"]) if c.endswith("_NR") else "-", cell(d["multi"])])
    R += Q.table(["null", "cấu hình", "đồ thị", "thêm", "bước NR", "≥ 2"], body) + [""]
    R += ["## Theo (µt; µw): ONMI trung bình và FDP của bước cuối", ""]
    reg = Q.regime()
    body = []
    for z in sorted(set(reg.values())):
        row = ["(%g; %g)" % z]
        for c in CONFIGS:
            rs = [r for r in rows if r["config"] == c and reg[r["net_id"]] == z]
            row.append("%s / %s" % (Q.f(Q.mean(Q.num(r["onmi"]) for r in rs)), Q.f(fdp(rs), 3)))
        body.append(row)
    R += Q.table(["(µt; µw)"] + [NAME[c] for c in CONFIGS], body) + [""]
    R += timing_section(J)
    (Q.OUT / "G1.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    jobs.write_json(Q.OUT / "g1.json", dict(J, status="ok"))
    print("Đã ghi G1.md")


def timing_section(J):
    from experiments import idle_timing as HT
    ts = [r for n in HT.select_nets(Q.DS) if (r := jobs.read_ok(timing_path(n)))]
    if not ts:
        return ["## Thời gian", "", "Chưa đo theo giao thức máy rảnh.", ""]
    med = lambda x: "%.1f [%.1f; %.1f]" % (statistics.median(x), *np.percentile(x, (25, 75)))
    tot = [totals(r) for r in ts]
    body = [["DOT-CCM, " + NAME[c], len(ts), med([t[c] for t in tot])] for c in CONFIGS]
    J["timing"] = {c: statistics.median(t[c] for t in tot) for c in CONFIGS}
    old = jobs.read_ok(HT.SUMMARY)
    for m in Q.MAIN:
        x = old["sets"][Q.DS][m]
        for k, tag in (("base_s", ""), ("total_seq_s", " + NR")):
            body.append([WHO[m] + tag, x["n_nets"], "%.1f [%.1f; %.1f]" % (x[k]["median"], *x[k]["iqr"])])
    return ["## Thời gian (giây, một luồng, chạy tuần tự, trung vị [IQR] trên 10 mạng)", "", "Dòng của 6 thuật toán lấy từ `timing_idle.json`, cùng 10 mạng.",
            ""] + Q.table(["cấu hình", "mạng", "giây"], body) + [""]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "timing", "score", "report"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    {"check": check, "run": run, "timing": timing, "score": score, "report": report}[a.cmd](a)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "one":
        check_one(sys.argv[3]) if sys.argv[2] == "check" else run_one(*sys.argv[2:])
    else:
        main()
