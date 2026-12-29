# E23 (results/explore/PLAN_E23.md): quy tắc C của E22 trên các bộ của bài (BM1, BM2, BM3, N = 5000), phủ đã lưu; chỉ mô tả.
#   python3 -m experiments.explore_calib_bench run | score | report
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from multiprocessing import Pool

import settings as S
from bench import datasets, jobs, stats
from experiments import explore_calib as C, explore_layer as L, phase2

OUT = S.RESULTS / "explore" / "calib_bench"
RAW = OUT / "raw"
SETS = L.SETS
MAIN = L.MAIN


def path(dataset, method, net_id):
    return RAW / dataset / method / ("%s.json" % net_id)


def run_net(dataset, net_id, method):
    S.preload_native_libs()
    import dotccm
    g0, truth = datasets.load(dataset, net_id)
    g = dotccm.canonical_graph(g0)
    cover = L.source(dataset, method, net_id)
    t0 = jobs.clock()
    s = C.scores(g, cover)
    t_layer = jobs.clock() - t0
    t0 = jobs.clock()
    t, info = C.calibrate(g, method)
    fin, adds = C.apply(s, cover, t)
    jobs.write_json(path(dataset, method, net_id), C._record(
        dataset, net_id, method, "C", cover, fin, adds, [set(c) for c in truth],
        {"threshold": t if t != float("inf") else None, "kept": len(s["keep"]) if s else 0,
         "layer_seconds": t_layer + jobs.clock() - t0, "calibration": info}))
    S.check_local_modules()
    print("[DONE] %s %s %s t %.3f" % (dataset, net_id, method, t))


def run(a):
    todo = [("net", ds, d["net_id"], m) for ds in SETS for d in datasets.list_networks(ds) for m in MAIN
            if L.source(ds, m, d["net_id"]) is not None and not jobs.read_ok(path(ds, m, d["net_id"]))]
    heavy = lambda j: j[1] in (datasets.LARGE, "test3")
    todo.sort(key=lambda j: not heavy(j))

    def failed(job, rc, seconds):
        _, ds, n, m = job
        jobs.failure(path(ds, m, n), rc, seconds, a.time_limit, dataset=ds, net_id=n, method=m)

    return jobs.run("experiments.explore_calib_bench", todo, workers=a.workers, name="explore_calib_bench",
                    time_limit=a.time_limit, on_fail=failed, heavy=heavy, large_workers=a.large_workers,
                    log_of=lambda j: S.LOGS / "explore" / "calib_bench" / j[1] / ("%s_%s.log" % (j[2], j[3])))


def score(workers):
    js = [(ds, m, "C", d["net_id"], str(path(ds, m, d["net_id"]))) for ds in SETS for d in datasets.list_networks(ds)
          for m in MAIN if path(ds, m, d["net_id"]).exists()]
    print("Chấm %d phủ, %d tiến trình" % (len(js), workers), flush=True)
    with Pool(workers) as pool:
        rows = list(pool.imap_unordered(L.score_one, js, chunksize=4))
    for r in rows:
        if r["status"] == "ok":
            rec = jobs.read_ok(path(r["dataset"], r["method"], r["net_id"]))
            r["threshold"] = rec.get("threshold")
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    rows.sort(key=lambda r: (r["dataset"], r["method"], r["net_id"]))
    with (OUT / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("Đã ghi %s (%d dòng, %d không ok)" % (OUT / "scores.csv", len(rows), sum(r["status"] != "ok" for r in rows)))


def report():
    tab = L._load()
    with (OUT / "scores.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["status"] == "ok":
                tab[(r["dataset"], r["method"], "C", r["net_id"])] = r
    R = ["# E23: quy tắc C (ngưỡng hiệu chỉnh) trên các bộ của bài (mô tả)", "",
         "Sinh bằng `python3 -m experiments.explore_calib_bench report`. Kế hoạch: `PLAN_E23.md`. Phủ gốc và `E` lấy từ E20. "
         "ONMI-MGH, quy ước drop; BM1 trung bình theo tô-pô. p: Wilcoxon hai phía, không hiệu chỉnh, chỉ mô tả.", ""]
    for ds in ("test1", "test2", datasets.LARGE):
        R += ["## %s" % datasets.LABEL[ds], ""]
        rows = []
        for m in MAIN:
            v, e = L.compare(tab, ds, m, "C"), L.compare(tab, ds, m, "E")
            if not v:
                continue
            nets = [n for (d, mm, r, n) in tab if d == ds and mm == m and r == "C"]
            thr = [L._num(tab[(ds, m, "C", n)].get("threshold")) for n in nets]
            fin = [x for x in thr if x is not None]
            rows.append([m, "%.4f" % v["b"], "%.4f" % e["a"], "%.4f" % v["a"], "%+.4f" % v["diff"],
                         "[%+.4f; %+.4f]" % v["ci"], "%d/%d" % (v["win"], v["lose"]), stats.fp(v["p"]),
                         "%.1f" % v["added"], stats.f3(v["fdp"]),
                         "%.2f (%d ∞)" % (statistics.median(fin), len(thr) - len(fin)) if fin else "∞",
                         stats.f3(v["sec"], 1)])
        R += L._table(["Thuật toán", "gốc", "E", "C", "C − gốc", "CI 95%", "hơn/kém", "p", "thêm/mạng", "FDP thêm",
                       "ngưỡng (trung vị)", "giây"], rows) + [""]
    R += ["## BM3 (protein; trung bình 4 mạng: gốc → E → C)", ""]
    rows = []
    for m in MAIN:
        cells = []
        for k in L.CX:
            vals = []
            for rule in ("base", "E", "C"):
                xs = [L._num(tab[x][k]) for x in tab if x[0] == "test3" and x[1] == m and x[2] == rule]
                xs = [x for x in xs if x is not None]
                vals.append("%.3f" % statistics.mean(xs) if xs else "-")
            cells.append(" → ".join(vals))
        rows.append([m] + cells)
    R += L._table(["Thuật toán", "MMR", "Acc", "Frac", "ONMI (protein có nhãn)"], rows) + [""]
    (S.RESULTS / "explore" / "E23.md").write_text("\n".join(R), encoding="utf-8")
    print("Đã ghi %s" % (S.RESULTS / "explore" / "E23.md"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "report"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--large-workers", type=int, default=2)
    ap.add_argument("--time-limit", type=int, default=21600)
    a = ap.parse_args(argv)
    {"run": lambda: run(a), "score": lambda: score(a.workers), "report": report}[a.cmd]()


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "one":
        run_net(*sys.argv[3:6])
    else:
        main()
