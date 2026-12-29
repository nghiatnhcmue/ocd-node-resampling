# E21 (results/explore/PLAN_E21.md): lớp xác nhận của E20 trên LFR seed mới (fresh1, fresh5), thuật toán nền chạy lần đầu.
#   python3 -m experiments.explore_layer_fresh run       chạy thuật toán nền, áp lớp, chạy null còn thiếu
#   python3 -m experiments.explore_layer_fresh score     chấm, ghi results/explore/layer_fresh/scores.csv
#   python3 -m experiments.explore_layer_fresh report    ghi results/explore/E21.md
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from multiprocessing import Pool

import numpy as np

import settings as S
from bench import datasets, jobs, stats
from experiments import explore_audit, explore_layer as L, explore_scale, null, phase2

OUT = S.RESULTS / "explore" / "layer_fresh"
SRC = OUT / "source"
RAW = OUT / "raw"
NULL = OUT / "null"
SETS = ("fresh1", "fresh5")
TESTED = "fresh1"
MAIN = L.MAIN
SEED = explore_scale.SEED
BOOT_SEED = 2021


def src_path(dataset, method, net_id):
    return SRC / dataset / method / ("%s.json" % net_id)


def path(dataset, method, rule, net_id):
    return RAW / dataset / method / rule / ("%s.json" % net_id)


def null_path(dataset, method, net_id):
    return NULL / dataset / method / ("%s.json" % net_id)


def null_nets():
    return [(ds, n) for ds, n in explore_scale.null_networks() if ds in SETS]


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
    res, kept = L.layer(g, cover)
    sec = jobs.clock() - t0
    for r, (fin, adds) in res.items():
        jobs.write_json(path(dataset, method, r, net_id), {
            "status": "ok", "dataset": dataset, "net_id": net_id, "method": method, "rule": r,
            "cover": [sorted(c) for c in fin], "added": len(adds), "nodes": len({u for u, _ in adds}),
            "false_adds": phase2.false_adds(tr, cover, adds) if adds else 0, "K": len(cover), "kept": kept,
            "layer_seconds": sec})
    S.check_local_modules()
    print("[DONE] %s %s %s K %d" % (dataset, net_id, method, len(cover)))


def run_null(dataset, net_id, method):
    S.preload_native_libs()
    import dotccm
    from dotccm.ccm import CCM
    g = dotccm.canonical_graph(datasets.load(dataset, net_id)[0])
    h = dotccm.canonical_graph(null.null_graph(CCM(g), np.random.default_rng(SEED)))
    n = h.number_of_nodes()
    rec = {"status": "ok", "dataset": dataset, "net_id": net_id, "method": method, "seed": SEED, "n_nodes": n,
           "n_edges": h.number_of_edges()}
    t0 = jobs.clock()
    try:
        cover = explore_audit.detect(method, h)
    except Exception as e:
        cover, rec["detector_error"] = [], "%s: %s" % (type(e).__name__, e)
    rec["detect_seconds"] = jobs.clock() - t0
    res, kept = L.layer(h, cover)
    rec.update({"K": len(cover), "kept": kept, "coverage": len(set().union(*cover)) / n if cover else 0.0,
                "rules": {r: {"added": len(a), "nodes": len({u for u, _ in a}) / n} for r, (_, a) in res.items()}})
    S.check_local_modules()
    jobs.write_json(null_path(dataset, method, net_id), rec)
    print("[DONE] null %s %s %s kept %d E %.4f" % (dataset, net_id, method, kept, rec["rules"]["E"]["nodes"]))


def run(a):
    todo = [("net", ds, d["net_id"], m) for ds in SETS for d in datasets.list_networks(ds) for m in MAIN
            if not all(jobs.read_ok(path(ds, m, r, d["net_id"])) for r in L.RULES)]
    todo += [("null", ds, n, m) for ds, n in null_nets() for m in MAIN if not jobs.read_ok(null_path(ds, m, n))]
    heavy = lambda j: j[1] == "fresh5"
    todo.sort(key=lambda j: not heavy(j))

    def failed(job, rc, seconds):
        kind, ds, n, m = job
        jobs.failure(src_path(ds, m, n) if kind == "net" else null_path(ds, m, n), rc, seconds, a.time_limit,
                     dataset=ds, net_id=n, method=m)

    return jobs.run("experiments.explore_layer_fresh", todo, workers=a.workers, name="explore_layer_fresh",
                    time_limit=a.time_limit, on_fail=failed, heavy=heavy, large_workers=a.large_workers,
                    log_of=lambda j: S.LOGS / "explore" / "layer_fresh" / j[1] / ("%s_%s_%s.log" % (j[0], j[2], j[3])))


def score_jobs():
    out = []
    for ds in SETS:
        for d in datasets.list_networks(ds):
            n = d["net_id"]
            for m in MAIN:
                if not jobs.read_ok(src_path(ds, m, n)):
                    continue
                out.append((ds, m, "base", n, str(src_path(ds, m, n))))
                out += [(ds, m, r, n, str(path(ds, m, r, n))) for r in L.RULES if path(ds, m, r, n).exists()]
            for v, r in (("pre", "base"), ("E", "E")):
                p = explore_scale.path(ds, v, n)
                if p.exists():
                    out.append((ds, "dotccm", r, n, str(p)))
    return out


def score(workers):
    js = score_jobs()
    print("Chấm %d phủ, %d tiến trình" % (len(js), workers), flush=True)
    rows = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(L.score_one, js, chunksize=4), 1):
            rows.append(r)
            if i % 500 == 0 or i == len(js):
                print("  %d/%d" % (i, len(js)), flush=True)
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


def nulls():
    out = {}
    for ds, n in null_nets():
        for m in MAIN:
            out.setdefault((m, "N = 5000" if ds == "fresh5" else "N = 1000"), []).append(jobs.read_ok(null_path(ds, m, n)))
    ref = {}
    for ds, n in null_nets():
        r = jobs.read_ok(explore_scale.null_path(ds, n))
        if r:
            ref.setdefault("N = 5000" if ds == "fresh5" else "N = 1000", []).append(r["variants"]["E"]["nodes"])
    return out, ref


def report():
    L.BOOT_SEED = BOOT_SEED
    tab = _load()
    tst = {m: L.compare(tab, TESTED, m, "E") for m in MAIN}
    ok = [m for m in MAIN if tst[m]]
    for m, p in zip(ok, L.bh([tst[m]["p"] for m in ok])):
        v = tst[m]
        v["p_bh"] = p
        v["class"] = "tăng" if v["diff"] > 0 and p <= L.Q else "giảm" if v["diff"] < 0 and p <= L.Q else "không đổi"
    nl, ref = nulls()
    down = [m for m in ok if tst[m]["class"] == "giảm"]
    up = [m for m in ok if tst[m]["class"] == "tăng"]
    bad_null = [m for m in MAIN if not L.null_rate(nl.get((m, "N = 1000"), []), "E") <= L.NULL_MAX]
    missing = [m for m in MAIN if not tst[m]]
    if not down and not bad_null and not missing and len(up) >= L.MIN_UP:
        verdict = "Dùng chung được"
    elif not down and not bad_null and not missing:
        verdict = "An toàn nhưng ít tác dụng"
    else:
        verdict = "Không dùng chung"
    nets = {d["net_id"]: d for d in datasets.list_networks(TESTED)}
    fails = {m: sum(1 for n in nets if not jobs.read_ok(src_path(TESTED, m, n))) for m in MAIN}
    R = ["# E21: lớp xác nhận của E20 trên LFR seed mới", "",
         "Sinh bằng `python3 -m experiments.explore_layer_fresh report`. Kế hoạch: `PLAN_E21.md`. ONMI-MGH, quy ước drop; "
         "hiệu = sau lớp − phủ gốc, theo mạng. Thời gian lớp: trung vị, giây (mô tả).", "",
         "## fresh N = 1000 (100 mạng): quy tắc E", ""]
    rows = []
    for m in MAIN:
        v = tst[m]
        if not v:
            rows.append([m, fails[m]] + ["-"] * 11)
            continue
        rows.append([m, fails[m], "%.4f" % v["b"], "%.4f" % v["a"], "%+.4f" % v["diff"], "[%+.4f; %+.4f]" % v["ci"],
                     "%d/%d" % (v["win"], v["lose"]), stats.fp(v["p"]), stats.fp(v["p_bh"]), v["class"],
                     "%.1f" % v["added"], stats.f3(v["fdp"]), stats.f3(v["sec"], 1)])
    v = L.compare(tab, TESTED, "dotccm", "E")
    if v:
        rows.append(["dotccm (E10, mô tả)", 0, "%.4f" % v["b"], "%.4f" % v["a"], "%+.4f" % v["diff"],
                     "[%+.4f; %+.4f]" % v["ci"], "%d/%d" % (v["win"], v["lose"]), stats.fp(v["p"]), "-", "-",
                     "%.1f" % v["added"], stats.f3(v["fdp"]), "-"])
    R += L._table(["Thuật toán", "lỗi", "gốc", "sau lớp", "hiệu", "CI 95%", "hơn/kém", "p", "p_BH", "kết luận", "thêm/mạng",
                   "FDP thêm", "giây"], rows) + [""]
    R += ["Theo chồng lấn (hiệu ONMI-MGH trung bình, hơn/kém):", ""]
    rows = []
    for m in MAIN + ("dotccm",):
        cells = []
        for name, keep in (("o_n = 0", lambda d: int(d["on"]) == 0), ("o_n > 0", lambda d: int(d["on"]) > 0)):
            ds = [(_n, _d) for _n, _d in nets.items() if keep(_d)]
            diffs = [float(tab[(TESTED, m, "E", n)]["onmi_mgh"]) - float(tab[(TESTED, m, "base", n)]["onmi_mgh"])
                     for n, _ in ds if (TESTED, m, "E", n) in tab and (TESTED, m, "base", n) in tab]
            cells.append("%+.4f (%d/%d, n %d)" % (statistics.mean(diffs), sum(x > 1e-12 for x in diffs),
                                                  sum(x < -1e-12 for x in diffs), len(diffs)) if diffs else "-")
        rows.append([m] + cells)
    R += L._table(["Thuật toán", "o_n = 0", "o_n > 0"], rows) + [""]
    R += ["Omega và F1 (hiệu sau lớp E − gốc):", ""]
    rows = []
    for m in MAIN:
        vs = [L.compare(tab, TESTED, m, "E", k) for k in ("omega", "f1")]
        if all(vs):
            rows.append([m] + ["%+.4f (%d/%d)" % (x["diff"], x["win"], x["lose"]) for x in vs])
    R += L._table(["Thuật toán", "Omega", "F1"], rows) + [""]
    R += ["Biến thể và độ nhạy ngưỡng (hiệu ONMI-MGH; FDP thêm):", ""]
    rows = []
    for m in MAIN:
        cells = []
        for r in L.RULES:
            x = L.compare(tab, TESTED, m, r)
            cells.append("%+.4f; %s" % (x["diff"], stats.f3(x["fdp"])) if x else "-")
        rows.append([m] + cells)
    R += L._table(["Thuật toán"] + list(L.RULES), rows) + [""]
    R += ["## Null của E10 (tỉ lệ đỉnh nhận mức thuộc thêm, trung bình theo đồ thị)", ""]
    rows = []
    for m in MAIN:
        for size in ("N = 1000", "N = 5000"):
            recs = nl.get((m, size), [])
            okr = [r for r in recs if r]
            rows.append([m, size, "%d/%d" % (len(okr), len(recs)), sum(1 for r in okr if r.get("detector_error")),
                         sum(r["kept"] >= 2 for r in okr)] + [stats.f3(L.null_rate(recs, r)) for r in
                                                               ("E", "noshare", "nobh", "t025")])
    for size in ("N = 1000", "N = 5000"):
        if ref.get(size):
            rows.append(["dotccm (E10)", size, len(ref[size]), "-", "-", stats.f3(statistics.mean(ref[size])), "-", "-", "-"])
    R += L._table(["Thuật toán", "cỡ", "đồ thị", "thuật toán lỗi", "≥ 2 cộng đồng giữ", "E", "noshare", "nobh", "t025"],
                  rows) + [""]
    R += ["## fresh N = 5000 (mô tả, 6 mạng)", ""]
    rows = []
    for m in MAIN + ("dotccm",):
        v = L.compare(tab, "fresh5", m, "E")
        if v:
            rows.append([m, "%.4f" % v["b"], "%.4f" % v["a"], "%+.4f" % v["diff"], "%d/%d" % (v["win"], v["lose"]),
                         "%.1f" % v["added"], stats.f3(v["fdp"]), stats.f3(v["sec"], 1)])
    R += L._table(["Thuật toán", "gốc", "sau lớp", "hiệu", "hơn/kém", "thêm/mạng", "FDP thêm", "giây"], rows) + [""]
    R += ["## Quyết định theo kế hoạch", "",
          "- Thiếu kết quả: %s" % (", ".join(missing) or "không có"),
          "- Giảm: %s" % (", ".join(down) or "không có"),
          "- Tăng: %d/6 (%s); cần ≥ %d" % (len(up), ", ".join(up) or "không có", L.MIN_UP),
          "- Null N = 1000 không đạt (> %.2f): %s" % (L.NULL_MAX, ", ".join(bad_null) or "không có"), "",
          "**%s**." % verdict, ""]
    (S.RESULTS / "explore" / "E21.md").write_text("\n".join(R), encoding="utf-8")
    print("Đã ghi %s" % (S.RESULTS / "explore" / "E21.md"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "report"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--large-workers", type=int, default=1)
    ap.add_argument("--time-limit", type=int, default=14400)
    a = ap.parse_args(argv)
    {"run": lambda: run(a), "score": lambda: score(a.workers), "report": report}[a.cmd]()


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "one":
        (run_null if sys.argv[2] == "null" else run_net)(*sys.argv[3:6])
    else:
        main()
