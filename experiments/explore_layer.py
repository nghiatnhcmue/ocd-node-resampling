# E20 (results/explore/PLAN_E20.md): lớp xác nhận thành viên cạnh tranh (quy tắc E) áp lên phủ của nhiều thuật toán.
#   python3 -m experiments.explore_layer run       áp lớp trên các mạng và đồ thị null còn thiếu
#   python3 -m experiments.explore_layer score     chấm, ghi results/explore/layer/scores.csv
#   python3 -m experiments.explore_layer report    ghi results/explore/E20.md
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from multiprocessing import Pool

import numpy as np

import settings as S
from bench import datasets, jobs, stats
from experiments import explore_audit, explore_bench, explore_competitive, null, phase2

OUT = S.RESULTS / "explore" / "layer"
RAW = OUT / "raw"
NULL = OUT / "null"
SETS = ("test1", "test2", "test3", datasets.LARGE)
TESTED = ("test1", "test2")
MAIN = ("oslom", "clusterone", "infomap", "slpa", "bigclam", "danmf")
EXTRA = ("aslpaw", "wghac")
T_BH = 0.5
T_PROD = 1.75
Q_BH = 0.1
SENS = {"t025": 0.25, "t1": 1.0, "t2": 2.0}
RULES = ("E", "noshare", "nobh") + tuple(SENS)
SEED = explore_competitive.SEED
Q = 0.05
NULL_MAX = 0.05
MIN_UP = 3
BOOT = 10000
BOOT_SEED = 2020
METRICS = ("onmi_mgh", "omega", "f1")
CX = ("cx_mmr", "cx_acc", "cx_frac", "cx_onmi_mgh")


def path(dataset, method, rule, net_id):
    return RAW / dataset / method / rule / ("%s.json" % net_id)


def null_path(dataset, method, net_id):
    return NULL / dataset / method / ("%s.json" % net_id)


def source(dataset, method, net_id):
    r = jobs.read_ok(S.RAW / dataset / method / ("%s.json" % net_id))
    return [set(int(x) for x in c) for c in r["cover"] if c] if r and r.get("cover") else None


# chỉ thêm: cộng đồng 2..n/2 đỉnh là lõi của chính nó; trả phủ sau lớp và các cặp thêm (u, chỉ số cộng đồng trong cover)
def layer(g, cover):
    from dotccm import competitive, cpoisson
    from dotccm.ccm import CCM
    n = g.number_of_nodes()
    keep = [j for j, c in enumerate(cover) if 2 <= len(c) <= n / 2]
    acc = {}
    if keep:
        kept = [set(cover[j]) for j in keep]
        model = CCM(g)
        law = cpoisson.make_law(g, model, "gamma")
        P = cpoisson.node_core_pvalues(g, kept, model, "cpoisson", law)[0]
        member, share = competitive.shares(g, model, kept)
        adj = competitive.bh_adjusted(P, member)
        sc = competitive.scores(adj, share)
        acc["E"] = (sc >= T_BH) & ~member
        acc["noshare"] = (adj <= Q_BH) & ~member
        acc["nobh"] = competitive.accept(P, share, member, T_PROD)
        for k, t in SENS.items():
            acc[k] = (sc >= t) & ~member
    out = {}
    for r in RULES:
        adds = [(int(model.nodes[i]), keep[j]) for i, j in zip(*np.nonzero(acc[r]))] if keep else []
        fin = [set(c) for c in cover]
        for u, j in adds:
            fin[j].add(u)
        out[r] = (fin, adds)
    return out, len(keep)


def run_net(dataset, net_id):
    S.preload_native_libs()
    import dotccm
    g0, truth = datasets.load(dataset, net_id)
    g = dotccm.canonical_graph(g0)
    tr = [set(c) for c in truth]
    for m in MAIN + EXTRA:
        cover = source(dataset, m, net_id)
        if cover is None:
            continue
        t0 = jobs.clock()
        res, kept = layer(g, cover)
        sec = jobs.clock() - t0
        for r, (fin, adds) in res.items():
            jobs.write_json(path(dataset, m, r, net_id), {
                "status": "ok", "dataset": dataset, "net_id": net_id, "method": m, "rule": r,
                "cover": [sorted(c) for c in fin], "added": len(adds), "nodes": len({u for u, _ in adds}),
                "false_adds": phase2.false_adds(tr, cover, adds) if adds else 0, "K": len(cover), "kept": kept,
                "layer_seconds": sec})
    S.check_local_modules()
    print("[DONE] %s %s" % (dataset, net_id))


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
    res, kept = layer(h, cover)
    rec.update({"K": len(cover), "kept": kept, "coverage": len(set().union(*cover)) / n if cover else 0.0,
                "rules": {r: {"added": len(a), "nodes": len({u for u, _ in a}) / n} for r, (_, a) in res.items()}})
    S.check_local_modules()
    jobs.write_json(null_path(dataset, method, net_id), rec)
    print("[DONE] null %s %s %s kept %d E %.4f" % (dataset, net_id, method, kept, rec["rules"]["E"]["nodes"]))


def net_done(dataset, net_id):
    return all(jobs.read_ok(path(dataset, m, r, net_id)) for m in MAIN + EXTRA if source(dataset, m, net_id) is not None
               for r in RULES)


def null_jobs():
    return [(ds, n, m) for ds, n in explore_competitive.null_networks() for m in MAIN]


def run(a):
    todo = [("net", ds, d["net_id"]) for ds in SETS for d in datasets.list_networks(ds) if not net_done(ds, d["net_id"])]
    todo += [("null",) + j for j in null_jobs() if not jobs.read_ok(null_path(j[0], j[2], j[1]))]
    heavy = lambda j: j[1] in (datasets.LARGE, "test3")
    todo.sort(key=lambda j: not heavy(j))

    def failed(job, rc, seconds):
        if job[0] == "null":
            jobs.failure(null_path(job[1], job[3], job[2]), rc, seconds, a.time_limit, dataset=job[1], net_id=job[2], method=job[3])

    return jobs.run("experiments.explore_layer", todo, workers=a.workers, name="explore_layer", time_limit=a.time_limit,
                    on_fail=failed, heavy=heavy, large_workers=a.large_workers,
                    log_of=lambda j: S.LOGS / "explore" / "layer" / j[1] / ("%s.log" % "_".join(j[2:] if j[0] == "net"
                                                                                                 else ("null",) + j[2:])))


# --- chấm (quy ước drop như bài) ---

def score_one(job):
    ds, method, rule, net_id, p = job
    base = {"dataset": ds, "method": method, "rule": rule, "net_id": net_id}
    try:
        S.preload_native_libs()
        import dotccm
        from bench import metrics
        r = json.loads(open(p).read())
        cover = [set(int(x) for x in c) for c in r.get("cover", []) if c]
        if r.get("status") != "ok" or not cover:
            return dict(base, status=r.get("status") or "empty")
        g0, truth = datasets.load(ds, net_id)
        g = dotccm.canonical_graph(g0)
        row = dict(base, status="ok", n_communities=len(cover), added=r.get("added", 0),
                   false_adds=r.get("false_adds", 0), layer_seconds=r.get("layer_seconds"))
        row.update(metrics.evaluate(ds, g, cover, truth))
        if ds == "test3":
            pred = metrics.restrict(cover, truth)
            row.update({"cx_" + k: v for k, v in metrics.complex_scores(pred, truth).items()})
            labeled = set().union(*truth)
            if pred:
                row["cx_onmi_mgh"] = metrics._metrics(g.subgraph(labeled).copy(), pred, truth)["onmi_mgh"]
        return row
    except Exception as e:
        return dict(base, status="error: %s: %s" % (type(e).__name__, e))


def score_jobs():
    out = []
    for ds in SETS:
        for d in datasets.list_networks(ds):
            n = d["net_id"]
            for m in MAIN + EXTRA:
                src = S.RAW / ds / m / ("%s.json" % n)
                if source(ds, m, n) is None:
                    continue
                out.append((ds, m, "base", n, str(src)))
                out += [(ds, m, r, n, str(path(ds, m, r, n))) for r in RULES if path(ds, m, r, n).exists()]
            for v, r in (("pre", "base"), ("E", "E")):
                p = explore_bench.path(ds, v, n)
                if p.exists():
                    out.append((ds, "dotccm", r, n, str(p)))
    return out


def score(workers):
    js = score_jobs()
    print("Chấm %d phủ, %d tiến trình" % (len(js), workers), flush=True)
    rows = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(score_one, js, chunksize=4), 1):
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


# --- báo cáo ---

def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _load():
    with (OUT / "scores.csv").open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] == "ok"]
    tab = {}
    for r in rows:
        tab[(r["dataset"], r["method"], r["rule"], r["net_id"])] = r
    return tab


def bh(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out, best = [1.0] * m, 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        best = min(best, ps[i] * m / (rank + 1))
        out[i] = min(best, 1.0)
    return out


def boot_ci(diffs):
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def topo(ds):
    return {d["net_id"]: (d["topology_id"] if ds == "test1" else d["net_id"]) for d in datasets.list_networks(ds)}


def compare(tab, ds, method, rule, metric="onmi_mgh"):
    keys = topo(ds)
    vals = {}
    for n, k in keys.items():
        a, b = tab.get((ds, method, rule, n)), tab.get((ds, method, "base", n))
        if a and b and _num(a[metric]) is not None and _num(b[metric]) is not None:
            vals.setdefault(k, []).append((_num(a[metric]), _num(b[metric])))
    if not vals:
        return None
    res = stats.paired(vals)
    diffs = [statistics.mean(x for x, _ in v) - statistics.mean(y for _, y in v) for v in vals.values()]
    res["ci"] = boot_ci(diffs)
    res["a"] = statistics.mean(statistics.mean(x for x, _ in v) for v in vals.values())
    res["b"] = statistics.mean(statistics.mean(y for _, y in v) for v in vals.values())
    nets = [n for n in keys if (ds, method, rule, n) in tab]
    res["added"] = statistics.mean(int(tab[(ds, method, rule, n)]["added"]) for n in nets) if nets else 0
    ad = sum(int(tab[(ds, method, rule, n)]["added"]) for n in nets)
    res["fdp"] = sum(int(tab[(ds, method, rule, n)]["false_adds"]) for n in nets) / ad if ad else float("nan")
    secs = [_num(tab[(ds, method, rule, n)]["layer_seconds"]) for n in nets]
    secs = [s for s in secs if s is not None]
    res["sec"] = statistics.median(secs) if secs else None
    return res


def tests(tab):
    out = {(m, ds): compare(tab, ds, m, "E") for m in MAIN for ds in TESTED}
    keys = [k for k, v in out.items() if v]
    for k, p in zip(keys, bh([out[k]["p"] for k in keys])):
        v = out[k]
        v["p_bh"] = p
        v["class"] = "tăng" if v["diff"] > 0 and p <= Q else "giảm" if v["diff"] < 0 and p <= Q else "không đổi"
    return out


def null_table():
    out = {}
    for ds, n, m in null_jobs():
        r = jobs.read_ok(null_path(ds, m, n))
        size = "N = 5000" if ds == datasets.LARGE else "N = 1000"
        out.setdefault((m, size), []).append(r)
    ref = {}
    for ds, n in explore_competitive.null_networks():
        r = jobs.read_ok(explore_bench.null_path(ds, n))
        if r:
            ref.setdefault("N = 5000" if ds == datasets.LARGE else "N = 1000", []).append(r["variants"]["E"]["nodes"])
    return out, ref


def null_rate(recs, rule):
    ok = [r for r in recs if r]
    return statistics.mean(r["rules"][rule]["nodes"] for r in ok) if ok else float("nan")


def decide(tst, nulls):
    down = [k for k, v in tst.items() if v and v["class"] == "giảm"]
    up = sorted({m for (m, _), v in tst.items() if v and v["class"] == "tăng"})
    bad_null = [m for m in MAIN if not null_rate(nulls.get((m, "N = 1000"), []), "E") <= NULL_MAX]
    if not down and not bad_null and len(up) >= MIN_UP:
        verdict = "Dùng chung được"
    elif not down and not bad_null:
        verdict = "An toàn nhưng ít tác dụng"
    else:
        verdict = "Không dùng chung"
    return verdict, down, up, bad_null


def _table(head, rows):
    L = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    return L + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def repro(tab):
    old = {}
    with (S.RESULTS / "scores.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["status"] == "ok" and r.get("convention") == "drop":
                old[(r["dataset"], r["method"], r["net_id"])] = _num(r["onmi_mgh"])
    same = total = 0
    for (ds, m, rule, n), r in tab.items():
        if rule == "base" and m != "dotccm" and (ds, m, n) in old and old[(ds, m, n)] is not None:
            total += 1
            same += abs(_num(r["onmi_mgh"]) - old[(ds, m, n)]) <= 1e-9
    return same, total


def report():
    tab = _load()
    tst = tests(tab)
    nulls, ref = null_table()
    verdict, down, up, bad_null = decide(tst, nulls)
    same, total = repro(tab)
    L = ["# E20: lớp xác nhận thành viên cạnh tranh trên nhiều thuật toán", "",
         "Sinh bằng `python3 -m experiments.explore_layer report`. Kế hoạch: `PLAN_E20.md`. ONMI-MGH, quy ước drop. "
         "Hiệu = sau lớp − phủ gốc; BM1 trung bình theo tô-pô. FDP thêm = mức thuộc thêm sai / số thêm. "
         "Thời gian lớp: trung vị, giây, đồng hồ trong tiến trình (mô tả).", "",
         "Kiểm tái tạo: phủ gốc chấm lại trùng `results/scores.csv` ở %d/%d mạng." % (same, total), ""]
    for ds in TESTED:
        L += ["## %s: quy tắc E" % datasets.LABEL[ds], ""]
        rows = []
        for m in MAIN:
            v = tst.get((m, ds))
            if not v:
                rows.append([m] + ["-"] * 11)
                continue
            rows.append([m, "%.4f" % v["b"], "%.4f" % v["a"], "%+.4f" % v["diff"], "[%+.4f; %+.4f]" % v["ci"],
                         "%d/%d" % (v["win"], v["lose"]), stats.fp(v["p"]), stats.fp(v["p_bh"]), v["class"],
                         "%.1f" % v["added"], stats.f3(v["fdp"]), stats.f3(v["sec"], 1)])
        for m in EXTRA + ("dotccm",):
            v = compare(tab, ds, m, "E")
            if v:
                rows.append([m + " (mô tả)", "%.4f" % v["b"], "%.4f" % v["a"], "%+.4f" % v["diff"],
                             "[%+.4f; %+.4f]" % v["ci"], "%d/%d" % (v["win"], v["lose"]), stats.fp(v["p"]), "-", "-",
                             "%.1f" % v["added"], stats.f3(v["fdp"]), stats.f3(v["sec"], 1)])
        L += _table(["Thuật toán", "gốc", "sau lớp", "hiệu", "CI 95%", "hơn/kém", "p", "p_BH", "kết luận", "thêm/mạng",
                     "FDP thêm", "giây"], rows) + [""]
        L += ["Omega và F1 (hiệu sau lớp E − gốc):", ""]
        rows = []
        for m in MAIN + EXTRA:
            vs = [compare(tab, ds, m, "E", k) for k in ("omega", "f1")]
            if all(vs):
                rows.append([m] + ["%+.4f (%d/%d)" % (v["diff"], v["win"], v["lose"]) for v in vs])
        L += _table(["Thuật toán", "Omega", "F1"], rows) + [""]
        L += ["Biến thể đối chiếu và độ nhạy ngưỡng (hiệu ONMI-MGH; FDP thêm):", ""]
        rows = []
        for m in MAIN:
            cells = []
            for r in RULES:
                v = compare(tab, ds, m, r)
                cells.append("%+.4f; %s" % (v["diff"], stats.f3(v["fdp"])) if v else "-")
            rows.append([m] + cells)
        L += _table(["Thuật toán"] + list(RULES), rows) + [""]
    L += ["## Đồ thị null (tỉ lệ đỉnh nhận mức thuộc thêm, trung bình theo đồ thị)", ""]
    rows = []
    for m in MAIN:
        for size in ("N = 1000", "N = 5000"):
            recs = nulls.get((m, size), [])
            ok = [r for r in recs if r]
            err = sum(1 for r in ok if r.get("detector_error"))
            rows.append([m, size, "%d/%d" % (len(ok), len(recs)), err, sum(r["kept"] >= 2 for r in ok),
                         "%.1f" % statistics.mean(r["kept"] for r in ok) if ok else "-"] +
                        [stats.f3(null_rate(recs, r)) for r in ("E", "noshare", "nobh", "t025")])
    for size in ("N = 1000", "N = 5000"):
        if ref.get(size):
            rows.append(["dotccm (E12)", size, "%d" % len(ref[size]), "-", "-", "-", stats.f3(statistics.mean(ref[size])),
                         "-", "-", "-"])
    L += _table(["Thuật toán", "cỡ", "đồ thị", "thuật toán lỗi", "≥ 2 cộng đồng giữ", "cộng đồng giữ", "E", "noshare",
                 "nobh", "t025"], rows) + [""]
    L += ["## BM3 (protein, mô tả; trung bình 4 mạng)", ""]
    rows = []
    for m in MAIN + EXTRA + ("dotccm",):
        cells = []
        for k in CX:
            a = [_num(tab[k2][k]) for k2 in tab if k2[0] == "test3" and k2[1] == m and k2[2] == "E"]
            b = [_num(tab[k2][k]) for k2 in tab if k2[0] == "test3" and k2[1] == m and k2[2] == "base"]
            a, b = [x for x in a if x is not None], [x for x in b if x is not None]
            cells.append("%.3f → %.3f" % (statistics.mean(b), statistics.mean(a)) if a and b else "-")
        rows.append([m] + cells)
    L += _table(["Thuật toán", "MMR", "Acc", "Frac", "ONMI (protein có nhãn)"], rows) + [""]
    L += ["## N = 5000 (mô tả, 6 mạng)", ""]
    rows = []
    for m in MAIN + ("aslpaw", "dotccm"):
        v = compare(tab, datasets.LARGE, m, "E")
        if v:
            rows.append([m, "%.4f" % v["b"], "%.4f" % v["a"], "%+.4f" % v["diff"], "%d/%d" % (v["win"], v["lose"]),
                         "%.1f" % v["added"], stats.f3(v["fdp"]), stats.f3(v["sec"], 1)])
    L += _table(["Thuật toán", "gốc", "sau lớp", "hiệu", "hơn/kém", "thêm/mạng", "FDP thêm", "giây"], rows) + [""]
    L += ["## Quyết định theo kế hoạch", "",
          "- Giảm (BM1/BM2): %s" % (", ".join("%s %s" % (m, datasets.LABEL[d]) for m, d in down) or "không có"),
          "- Tăng ở ít nhất một bộ: %d/6 (%s); cần ≥ %d" % (len(up), ", ".join(up) or "không có", MIN_UP),
          "- Null N = 1000 không đạt (> %.2f): %s" % (NULL_MAX, ", ".join(bad_null) or "không có"), "",
          "**%s**." % verdict, ""]
    (S.RESULTS / "explore" / "E20.md").write_text("\n".join(L), encoding="utf-8")
    print("Đã ghi %s" % (S.RESULTS / "explore" / "E20.md"))
    return verdict


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "report"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--large-workers", type=int, default=1)
    ap.add_argument("--time-limit", type=int, default=14400)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a)
    elif a.cmd == "score":
        score(a.workers)
    else:
        report()


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "one":
        if sys.argv[2] == "null":
            run_null(*sys.argv[3:6])
        else:
            run_net(*sys.argv[3:5])
    else:
        main()
