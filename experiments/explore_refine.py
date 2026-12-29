# E32 (DEV_E31_E33.md): so lớp với hai cách hậu xử lý đã công bố nhận phủ của thuật toán bất kỳ.
#   OSLOM_R: OSLOM với -hint <phủ> -r 0 (chỉ tinh chỉnh phủ đưa vào, không tìm thêm), các tham số khác như OSLOM của bài
#   CAS: C' = {v : NIEF(v, C) >= tau}, NIEF = max(deg_C(v)/deg(v) - vol(C)/vol(V), 0) (Barrett và cộng sự 2025), không trọng số
#   CAS_ADD: hợp của C và C' (chỉ thêm, như lớp)
#   python3 -m experiments.explore_refine tune
#   python3 -m experiments.explore_refine run <bộ ...>
#   python3 -m experiments.explore_refine score <bộ ...>
#   python3 -m experiments.explore_refine pnull <bộ>
from __future__ import annotations

import argparse
import csv
import shutil
import statistics
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import explore_post as P

OUT = S.RESULTS / "explore" / "refine"
TAUS = (0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25)
TAU_AUTHORS = 0.10
TAU_FILE = OUT / "tau.json"
RULES = ("OSLOM_R", "CAS", "CAS10", "CAS_ADD")
OLD = ("E", "C", "FRAC_C", "LFM")


def path(ds, method, rule, net_id):
    return OUT / "raw" / ds / method / rule / ("%s.json" % net_id)


def nief(g, cover):
    nodes = list(g)
    idx = {u: i for i, u in enumerate(nodes)}
    deg = np.array([g.degree(u) for u in nodes], dtype=float)
    X = np.zeros((len(nodes), len(cover)))
    vol = np.zeros(len(cover))
    for j, c in enumerate(cover):
        for u in c:
            vol[j] += deg[idx[u]]
            for v in g[u]:
                X[idx[v], j] += 1
    f = np.divide(X, deg[:, None], out=np.zeros_like(X), where=deg[:, None] > 0) - vol[None, :] / deg.sum()
    return nodes, np.maximum(f, 0.0)


def cas(g, cover, tau, table=None):
    nodes, f = table or nief(g, cover)
    return [{nodes[i] for i in np.nonzero(f[:, j] >= tau)[0]} for j in range(len(cover))]


def oslom_refine(g, cover):
    binary = S.TOOLS / "oslom" / "OSLOM2" / "oslom_undir"
    root = S.TMP / "oslom_refine"
    root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=root))
    ids = {u: i + 1 for i, u in enumerate(g)}
    back = {i: u for u, i in ids.items()}
    try:
        (d / "network.dat").write_text("".join("%d %d %.12g\n" % (ids[u], ids[v], w) for u, v, w in g.edges(data="weight")))
        (d / "hint.dat").write_text("".join(" ".join(str(ids[u]) for u in sorted(c)) + "\n" for c in cover if len(c) >= 2))
        r = subprocess.run([str(binary), "-f", "network.dat", "-w", "-hint", "hint.dat", "-r", "0", "-hr", "0", "-seed", "42",
                            "-t", "0.1", "-cp", "0.5"], cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=7000)
        tp = d / "network.dat_oslo_files" / "tp"
        if r.returncode != 0 or not tp.is_file():
            raise RuntimeError("oslom_undir rc %d" % r.returncode)
        out = [{back[int(x)] for x in line.split()} for line in tp.read_text().splitlines() if line.strip() and line[0] != "#"]
        return [c for c in {frozenset(c) for c in out} if len(c) >= 2]
    finally:
        if d.parent == root:
            shutil.rmtree(d, ignore_errors=True)


def _load(ds, net_id):
    import dotccm
    g0, truth = datasets.load(ds, net_id)
    return dotccm.canonical_graph(g0), truth


def _onmi(ds, g, cover, truth):
    from bench import metrics
    return metrics.evaluate(ds, g, cover, truth)["onmi_mgh"]


def _tune(job):
    n, m = job
    S.preload_native_libs()
    g, truth = _load(P.TUNE_SET, n)
    cover = [set(c) for c in jobs.read_ok(P.src_path(P.TUNE_SET, m, n))["cover"]]
    t = nief(g, cover)
    rec = {"net_id": n, "method": m, "CAS": {}, "CAS_ADD": {}}
    for tau in TAUS:
        c = cas(g, cover, tau, t)
        full = [x for x in c if x]
        rec["CAS"]["%.3f" % tau] = _onmi(P.TUNE_SET, g, full, truth) if full else 0.0
        rec["CAS_ADD"]["%.3f" % tau] = _onmi(P.TUNE_SET, g, [a | b for a, b in zip(cover, c)], truth)
    return rec


def tune(workers):
    js = [(d["net_id"], m) for d in datasets.list_networks(P.TUNE_SET) for m in P.MAIN]
    with ProcessPoolExecutor(workers) as pool:
        recs = list(pool.map(_tune, js))
    out = {"status": "ok", "set": P.TUNE_SET, "grid": list(TAUS), "mean": {}, "per_method": {}, "records": recs}
    for rule in ("CAS", "CAS_ADD"):
        mean = {"%.3f" % t: statistics.mean(r[rule]["%.3f" % t] for r in recs) for t in TAUS}
        out["mean"][rule] = mean
        out[rule] = max(TAUS, key=lambda t: (round(mean["%.3f" % t], 10), t))
        out["per_method"][rule] = {m: {"%.3f" % t: statistics.mean(r[rule]["%.3f" % t] for r in recs if r["method"] == m)
                                       for t in TAUS} for m in P.MAIN}
    jobs.write_json(TAU_FILE, out)
    print("tau CAS %.3f (%.4f), CAS_ADD %.3f (%.4f)" % (out["CAS"], max(out["mean"]["CAS"].values()), out["CAS_ADD"],
                                                        max(out["mean"]["CAS_ADD"].values())))


def rules_on(g, cover):
    tau = jobs.read_ok(TAU_FILE)
    t = nief(g, cover)
    out = {}
    for rule in RULES:
        t0 = jobs.clock()
        if rule == "OSLOM_R":
            c = oslom_refine(g, cover)
        elif rule == "CAS_ADD":
            c = [a | b for a, b in zip(cover, cas(g, cover, tau["CAS_ADD"], t))]
        else:
            c = cas(g, cover, tau["CAS"] if rule == "CAS" else TAU_AUTHORS, t)
        out[rule] = ([set(x) for x in c if x], jobs.clock() - t0)
    return out


def _run(job):
    ds, n, m = job
    try:
        S.preload_native_libs()
        g, _ = _load(ds, n)
        cover = [set(c) for c in jobs.read_ok(P.src_path(ds, m, n))["cover"]]
        for rule, (c, sec) in rules_on(g, cover).items():
            jobs.write_json(path(ds, m, rule, n), {"status": "ok", "dataset": ds, "net_id": n, "method": m, "rule": rule,
                                                   "cover": sorted(sorted(x) for x in c), "seconds": sec})
        return "ok"
    except Exception as e:
        return "%s: %s: %s" % (job, type(e).__name__, e)


def run(sets, workers):
    js = [(ds, d["net_id"], m) for ds in sets for d in datasets.list_networks(ds) for m in P.MAIN
          if jobs.read_ok(P.src_path(ds, m, d["net_id"])) and not all(jobs.read_ok(path(ds, m, r, d["net_id"])) for r in RULES)]
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(_run, js))
    print("Xong %d việc, lỗi: %s" % (len(js), [r for r in res if r != "ok"][:5]))


# ONMI quy ước drop (chính) và singletons (phụ: đỉnh không được gán thành cụm một đỉnh), độ phủ
def _score(job):
    from bench import metrics
    ds, n, m = job
    S.preload_native_libs()
    g, truth = _load(ds, n)
    rows = []
    for rule in ("base",) + OLD + RULES:
        p = P.src_path(ds, m, n) if rule == "base" else path(ds, m, rule, n) if rule in RULES else P.path(ds, m, rule, n)
        r = jobs.read_ok(p)
        if not r:
            continue
        cover = [set(c) for c in r["cover"] if c]
        row = {"dataset": ds, "method": m, "rule": rule, "net_id": n, "K": len(cover)}
        if not cover:
            row.update(onmi=0.0, onmi_single=0.0, coverage=0.0, memberships=0.0)
        else:
            inside = set().union(*cover)
            key = "labeled_onmi_mgh" if ds in datasets.REAL else "onmi_mgh"
            s = metrics.evaluate(ds, g, cover, truth)
            one = metrics.evaluate(ds, g, cover + [{u} for u in g if u not in inside], truth) if len(inside) < len(g) else s
            row.update(onmi=s.get(key, 0.0), onmi_single=one.get(key, 0.0), omega=s["omega"], f1=s["f1"], onf1=s["onf1"],
                       coverage=len(inside) / len(g), memberships=sum(map(len, cover)) / len(g))
        rows.append(row)
    return rows


def score(sets, workers):
    for ds in sets:
        js = [(ds, d["net_id"], m) for d in datasets.list_networks(ds) for m in P.MAIN]
        with ProcessPoolExecutor(workers) as pool:
            rows = [r for x in pool.map(_score, js) for r in x]
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols]
        with (OUT / ("scores_%s.csv" % ds)).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print("Đã ghi %s: %d dòng" % (ds, len(rows)))


# null một phần: tỉ lệ đỉnh của F có số mức thuộc tăng so với phủ gốc
def _pnull(job):
    import zlib
    from experiments import explore_pnull as N
    ds, n, m, f = job
    S.preload_native_libs()
    r = jobs.read_ok(N.path(ds, m, f, n))
    if not r:
        return None
    g, _ = _load(ds, n)
    h, F = N.partial_null(g, float(f), np.random.default_rng([N.SEED, zlib.crc32(n.encode()), int(float(f) * 100)]))
    assert sorted(F) == r["F"]
    cover = [set(c) for c in r["cover"]]
    count = lambda cs: {u: sum(u in c for c in cs) for u in F}
    b = count(cover)
    out = {"dataset": ds, "net_id": n, "method": m, "frac": f}
    for rule, (c, _) in (rules_on(h, cover).items() if cover else []):
        a = count(c)
        out[rule] = sum(a[u] > b[u] for u in F) / len(F)
    return out


def pnull(ds, workers):
    from experiments import explore_pnull as N
    js = [(ds, n, m, f) for n in N.nets(ds) for m in P.MAIN for f in N.FRACS]
    with ProcessPoolExecutor(workers) as pool:
        recs = [r for r in pool.map(_pnull, js) if r]
    jobs.write_json(OUT / ("pnull_%s.json" % ds), {"status": "ok", "records": recs})
    for f in N.FRACS:
        for m in P.MAIN:
            rs = [r for r in recs if r["method"] == m and r["frac"] == f]
            print(f, m, len(rs), " ".join("%s %.3f" % (k, statistics.mean(r.get(k, 0.0) for r in rs)) for k in RULES) if rs else "")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("tune", "run", "score", "pnull"))
    ap.add_argument("sets", nargs="*")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    {"tune": lambda: tune(a.workers), "run": lambda: run(a.sets, a.workers), "score": lambda: score(a.sets, a.workers),
     "pnull": lambda: pnull(a.sets[0], a.workers)}[a.cmd]()


if __name__ == "__main__":
    main()
