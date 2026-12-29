# E22 (results/explore/PLAN_E22.md): lớp xác nhận có ngưỡng hiệu chỉnh bằng null của chính thuật toán, trên LFR seed mới (fresh2).
#   python3 -m experiments.explore_calib run       chạy thuật toán nền, hiệu chỉnh, áp lớp; chạy null còn thiếu
#   python3 -m experiments.explore_calib score     chấm, ghi results/explore/calib/scores.csv
#   python3 -m experiments.explore_calib report    ghi results/explore/E22.md
from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
from multiprocessing import Pool

import numpy as np

import settings as S
from bench import datasets, jobs, stats
from experiments import explore_audit, explore_layer as L, null, phase2

OUT = S.RESULTS / "explore" / "calib"
SRC = OUT / "source"
RAW = OUT / "raw"
NULL = OUT / "null"
DATASET = "fresh2"
MAIN = L.MAIN
T_MIN = L.T_BH
ALPHA = 0.025
CAL_SEEDS = (31001, 31002)
NULL_SEED = 22000
BOOT_SEED = 2022
RULES = ("E", "C")


def src_path(dataset, method, net_id):
    return SRC / dataset / method / ("%s.json" % net_id)


def path(dataset, method, rule, net_id):
    return RAW / dataset / method / rule / ("%s.json" % net_id)


def null_path(dataset, method, net_id):
    return NULL / dataset / method / ("%s.json" % net_id)


# điểm −log10 p_BH × share của mọi cặp (u, C) với u ∉ C, trên các cộng đồng 2..n/2 đỉnh; điểm lớn nhất của từng đỉnh
def scores(g, cover):
    from dotccm import competitive, cpoisson
    from dotccm.ccm import CCM
    n = g.number_of_nodes()
    keep = [j for j, c in enumerate(cover) if 2 <= len(c) <= n / 2]
    if not keep:
        return None
    kept = [set(cover[j]) for j in keep]
    model = CCM(g)
    law = cpoisson.make_law(g, model, "gamma")
    P = cpoisson.node_core_pvalues(g, kept, model, "cpoisson", law)[0]
    member, share = competitive.shares(g, model, kept)
    sc = np.where(member, -np.inf, competitive.scores(competitive.bh_adjusted(P, member), share))
    return {"sc": sc, "keep": keep, "nodes": [int(u) for u in model.nodes], "n": n}


def apply(s, cover, t):
    fin = [set(c) for c in cover]
    if s is None or not np.isfinite(t):
        return fin, []
    adds = [(s["nodes"][i], s["keep"][j]) for i, j in zip(*np.nonzero(s["sc"] >= t))]
    for u, j in adds:
        fin[j].add(u)
    return fin, adds


def null_of(g, seed):
    import dotccm
    from dotccm.ccm import CCM
    return dotccm.canonical_graph(null.null_graph(CCM(g), np.random.default_rng(seed)))


# ngưỡng nhỏ nhất ≥ T_MIN để tỉ lệ đỉnh nhận mức thuộc thêm, trung bình trên các null của g, ≤ ALPHA
def calibrate(g, method):
    tops = []
    info = []
    for seed in CAL_SEEDS:
        h = null_of(g, seed)
        t0 = jobs.clock()
        try:
            cover = explore_audit.detect(method, h)
        except Exception as e:
            cover = []
            info.append({"seed": seed, "detector_error": "%s: %s" % (type(e).__name__, e)})
        s = scores(h, cover)
        top = s["sc"].max(1) if s is not None and s["sc"].shape[1] else np.full(h.number_of_nodes(), -np.inf)
        tops.append(top)
        info.append({"seed": seed, "K": len(cover), "kept": len(s["keep"]) if s else 0,
                     "rate_at_min": float((top >= T_MIN).mean()), "seconds": jobs.clock() - t0})
    rate = lambda t: statistics.mean(float((x >= t).mean()) for x in tops)
    cands = sorted({T_MIN} | {float(v) for x in tops for v in x if np.isfinite(v) and v > T_MIN})
    t = next((c for c in cands if rate(c) <= ALPHA), None)
    return (float("inf") if t is None else t), info


def _record(dataset, net_id, method, rule, cover, fin, adds, tr, extra):
    rec = {"status": "ok", "dataset": dataset, "net_id": net_id, "method": method, "rule": rule,
           "cover": [sorted(c) for c in fin], "added": len(adds), "nodes": len({u for u, _ in adds}), "K": len(cover)}
    if tr is not None:
        rec["false_adds"] = phase2.false_adds(tr, cover, adds) if adds else 0
    rec.update(extra)
    return rec


def run_net(dataset, net_id, method):
    S.preload_native_libs()
    import dotccm
    g0, truth = datasets.load(dataset, net_id)
    g = dotccm.canonical_graph(g0)
    tr = [set(c) for c in truth]
    t0 = jobs.clock()
    cover = explore_audit.detect(method, g)
    jobs.write_json(src_path(dataset, method, net_id), {"status": "ok", "dataset": dataset, "net_id": net_id,
                                                        "method": method, "cover": [sorted(c) for c in cover],
                                                        "seconds": jobs.clock() - t0})
    t0 = jobs.clock()
    s = scores(g, cover)
    t_layer = jobs.clock() - t0
    t0 = jobs.clock()
    t, info = calibrate(g, method)
    t_cal = jobs.clock() - t0
    for rule, thr in (("E", T_MIN), ("C", t)):
        fin, adds = apply(s, cover, thr)
        jobs.write_json(path(dataset, method, rule, net_id), _record(
            dataset, net_id, method, rule, cover, fin, adds, tr,
            {"threshold": thr if np.isfinite(thr) else None, "kept": len(s["keep"]) if s else 0,
             "layer_seconds": t_layer + (t_cal if rule == "C" else 0.0), "calibration": info if rule == "C" else None}))
    S.check_local_modules()
    print("[DONE] %s %s %s K %d t %.3f" % (dataset, net_id, method, len(cover), t))


def run_null(dataset, net_id, method):
    S.preload_native_libs()
    import dotccm
    g = dotccm.canonical_graph(datasets.load(dataset, net_id)[0])
    h = null_of(g, NULL_SEED)
    n = h.number_of_nodes()
    rec = {"status": "ok", "dataset": dataset, "net_id": net_id, "method": method, "seed": NULL_SEED, "n_nodes": n,
           "n_edges": h.number_of_edges()}
    try:
        cover = explore_audit.detect(method, h)
    except Exception as e:
        cover, rec["detector_error"] = [], "%s: %s" % (type(e).__name__, e)
    s = scores(h, cover)
    t, info = calibrate(h, method)
    rec.update({"K": len(cover), "kept": len(s["keep"]) if s else 0, "threshold": t if np.isfinite(t) else None,
                "calibration": info, "rules": {}})
    for rule, thr in (("E", T_MIN), ("C", t)):
        _, adds = apply(s, cover, thr)
        rec["rules"][rule] = {"added": len(adds), "nodes": len({u for u, _ in adds}) / n}
    S.check_local_modules()
    jobs.write_json(null_path(dataset, method, net_id), rec)
    print("[DONE] null %s %s %s E %.4f C %.4f t %.3f" % (dataset, net_id, method, rec["rules"]["E"]["nodes"],
                                                        rec["rules"]["C"]["nodes"], t))


# 12 null: mỗi µ_t 4 mạng, chọn bằng random.Random("fresh22-<µ>") như E10
def null_nets():
    nets = datasets.list_networks(DATASET)
    out = []
    for mu in (0.1, 0.3, 0.5):
        pool = sorted(d["net_id"] for d in nets if float(d["mu"]) == mu)
        out += [n for n in random.Random("fresh22-%s" % mu).sample(pool, 4)]
    return out


def run(a):
    todo = [("net", DATASET, d["net_id"], m) for d in datasets.list_networks(DATASET) for m in MAIN
            if not all(jobs.read_ok(path(DATASET, m, r, d["net_id"])) for r in RULES)]
    todo += [("null", DATASET, n, m) for n in null_nets() for m in MAIN if not jobs.read_ok(null_path(DATASET, m, n))]
    todo.sort(key=lambda j: (j[0] != "null", j[3] != "oslom"))

    def failed(job, rc, seconds):
        kind, ds, n, m = job
        jobs.failure(src_path(ds, m, n) if kind == "net" else null_path(ds, m, n), rc, seconds, a.time_limit,
                     dataset=ds, net_id=n, method=m)

    return jobs.run("experiments.explore_calib", todo, workers=a.workers, name="explore_calib", time_limit=a.time_limit,
                    on_fail=failed, log_of=lambda j: S.LOGS / "explore" / "calib" / ("%s_%s_%s.log" % (j[0], j[2], j[3])))


def score_jobs():
    out = []
    for d in datasets.list_networks(DATASET):
        n = d["net_id"]
        for m in MAIN:
            if jobs.read_ok(src_path(DATASET, m, n)):
                out.append((DATASET, m, "base", n, str(src_path(DATASET, m, n))))
                out += [(DATASET, m, r, n, str(path(DATASET, m, r, n))) for r in RULES if path(DATASET, m, r, n).exists()]
    return out


def score(workers):
    js = score_jobs()
    print("Chấm %d phủ, %d tiến trình" % (len(js), workers), flush=True)
    with Pool(workers) as pool:
        rows = list(pool.imap_unordered(L.score_one, js, chunksize=4))
    for r in rows:
        if r["status"] == "ok" and r["rule"] != "base":
            rec = jobs.read_ok(path(r["dataset"], r["method"], r["rule"], r["net_id"]))
            r["layer_seconds"] = rec.get("layer_seconds")
            r["threshold"] = rec.get("threshold")
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    rows.sort(key=lambda r: (r["dataset"], r["method"], r["rule"], r["net_id"]))
    with (OUT / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("Đã ghi %s (%d dòng, %d không ok)" % (OUT / "scores.csv", len(rows), sum(r["status"] != "ok" for r in rows)))


def _load():
    with (OUT / "scores.csv").open(encoding="utf-8") as fh:
        return {(r["dataset"], r["method"], r["rule"], r["net_id"]): r for r in csv.DictReader(fh) if r["status"] == "ok"}


def null_rate(recs, rule):
    ok = [r for r in recs if r]
    return statistics.mean(r["rules"][rule]["nodes"] for r in ok) if ok else float("nan")


def classify(tab, rule):
    res = {m: L.compare(tab, DATASET, m, rule) for m in MAIN}
    ok = [m for m in MAIN if res[m]]
    for m, p in zip(ok, L.bh([res[m]["p"] for m in ok])):
        v = res[m]
        v["p_bh"] = p
        v["class"] = "tăng" if v["diff"] > 0 and p <= L.Q else "giảm" if v["diff"] < 0 and p <= L.Q else "không đổi"
    return res


def report():
    L.BOOT_SEED = BOOT_SEED
    tab = _load()
    nl = {m: [jobs.read_ok(null_path(DATASET, m, n)) for n in null_nets()] for m in MAIN}
    nets = {d["net_id"]: d for d in datasets.list_networks(DATASET)}
    fails = {m: sum(1 for n in nets if not jobs.read_ok(src_path(DATASET, m, n))) for m in MAIN}
    R = ["# E22: lớp xác nhận có ngưỡng hiệu chỉnh bằng null của chính thuật toán (LFR seed mới, fresh2)", "",
         "Sinh bằng `python3 -m experiments.explore_calib report`. Kế hoạch: `PLAN_E22.md`. ONMI-MGH, quy ước drop; "
         "hiệu = sau lớp − phủ gốc, theo mạng (100 mạng). `E`: ngưỡng 0,5 (như E20); `C`: ngưỡng hiệu chỉnh. "
         "Giây: trung vị thời gian lớp (với `C` gồm cả hiệu chỉnh), mô tả.", ""]
    verdicts = {}
    for rule in RULES:
        res = classify(tab, rule)
        R += ["## Quy tắc %s" % rule, ""]
        rows = []
        for m in MAIN:
            v = res[m]
            if not v:
                rows.append([m, fails[m]] + ["-"] * 12)
                continue
            thr = [L._num(tab[(DATASET, m, rule, n)].get("threshold")) for n in nets if (DATASET, m, rule, n) in tab]
            fin = [x for x in thr if x is not None]
            rows.append([m, fails[m], "%.4f" % v["b"], "%.4f" % v["a"], "%+.4f" % v["diff"], "[%+.4f; %+.4f]" % v["ci"],
                         "%d/%d" % (v["win"], v["lose"]), stats.fp(v["p"]), stats.fp(v["p_bh"]), v["class"],
                         "%.1f" % v["added"], stats.f3(v["fdp"]),
                         "%.2f (%d ∞)" % (statistics.median(fin), len(thr) - len(fin)) if fin else "∞",
                         stats.f3(v["sec"], 1)])
        R += L._table(["Thuật toán", "lỗi", "gốc", "sau lớp", "hiệu", "CI 95%", "hơn/kém", "p", "p_BH", "kết luận",
                       "thêm/mạng", "FDP thêm", "ngưỡng (trung vị)", "giây"], rows) + [""]
        down = [m for m in MAIN if res[m] and res[m]["class"] == "giảm"]
        up = [m for m in MAIN if res[m] and res[m]["class"] == "tăng"]
        missing = [m for m in MAIN if not res[m]]
        bad = [m for m in MAIN if not null_rate(nl[m], rule) <= L.NULL_MAX]
        if not down and not bad and not missing and len(up) >= L.MIN_UP:
            verdicts[rule] = "Dùng chung được"
        elif not down and not bad and not missing:
            verdicts[rule] = "An toàn nhưng ít tác dụng"
        else:
            verdicts[rule] = "Không dùng chung"
        R += ["- Thiếu: %s; giảm: %s; tăng: %d/6 (%s); null không đạt: %s → **%s**" % (
            ", ".join(missing) or "không", ", ".join(down) or "không", len(up), ", ".join(up) or "không",
            ", ".join(bad) or "không", verdicts[rule]), ""]
        R += ["Theo chồng lấn (hiệu ONMI-MGH, hơn/kém):", ""]
        rows = []
        for m in MAIN:
            cells = []
            for keep in (lambda d: int(d["on"]) == 0, lambda d: int(d["on"]) > 0):
                diffs = [float(tab[(DATASET, m, rule, n)]["onmi_mgh"]) - float(tab[(DATASET, m, "base", n)]["onmi_mgh"])
                         for n, d in nets.items() if keep(d) and (DATASET, m, rule, n) in tab
                         and (DATASET, m, "base", n) in tab]
                cells.append("%+.4f (%d/%d, n %d)" % (statistics.mean(diffs), sum(x > 1e-12 for x in diffs),
                                                      sum(x < -1e-12 for x in diffs), len(diffs)) if diffs else "-")
            rows.append([m] + cells)
        R += L._table(["Thuật toán", "o_n = 0", "o_n > 0"], rows) + [""]
    R += ["## Null (12 đồ thị fresh2, seed %d; tỉ lệ đỉnh nhận mức thuộc thêm, trung bình theo đồ thị)" % NULL_SEED, ""]
    rows = []
    for m in MAIN:
        ok = [r for r in nl[m] if r]
        thr = [r["threshold"] for r in ok]
        fin = [x for x in thr if x is not None]
        rows.append([m, "%d/%d" % (len(ok), len(nl[m])), sum(1 for r in ok if r.get("detector_error")),
                     sum(r["kept"] >= 2 for r in ok), stats.f3(null_rate(nl[m], "E")), stats.f3(null_rate(nl[m], "C")),
                     stats.f3(max((r["rules"]["C"]["nodes"] for r in ok), default=float("nan"))),
                     "%.2f (%d ∞)" % (statistics.median(fin), len(thr) - len(fin)) if fin else "∞"])
    R += L._table(["Thuật toán", "đồ thị", "thuật toán lỗi", "≥ 2 cộng đồng giữ", "E", "C", "C lớn nhất",
                   "ngưỡng C (trung vị)"], rows) + [""]
    R += ["## Quyết định theo kế hoạch", "", "- `E`: **%s**" % verdicts["E"], "- `C` (chính): **%s**" % verdicts["C"], ""]
    (S.RESULTS / "explore" / "E22.md").write_text("\n".join(R), encoding="utf-8")
    print("Đã ghi %s" % (S.RESULTS / "explore" / "E22.md"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "report"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--time-limit", type=int, default=14400)
    a = ap.parse_args(argv)
    {"run": lambda: run(a), "score": lambda: score(a.workers), "report": report}[a.cmd]()


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "one":
        (run_null if sys.argv[2] == "null" else run_net)(*sys.argv[3:6])
    else:
        main()
