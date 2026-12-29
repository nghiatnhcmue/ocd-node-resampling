# E10 (results/explore/PLAN_E10.md): Pha II BH x tỉ phần trên LFR seed mới, Pha I dựng mới trên từng mạng.
#   python3 -m experiments.explore_scale                   chạy mạng và null còn thiếu
#   python3 -m experiments.explore_scale score             ghi results/explore/scale/scores.csv
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import null, phase2, rescore

OUT = S.RESULTS / "explore" / "scale"
RAW = OUT / "raw"
NULL = OUT / "null"
NETS = ("fresh1", "fresh5")
SEED = 10100
TAU = 0.2
T_BH = 0.5
T_PROD = 1.75
Q_BH = 0.1
VARIANTS = ("E", "pre", "v3", "v3t", "M", "bh")


def path(dataset, variant, net_id):
    return RAW / dataset / variant / ("%s.json" % net_id)


def null_path(dataset, net_id):
    return NULL / dataset / ("%s.json" % net_id)


def null_networks():
    nets = datasets.list_networks("fresh1")
    out = []
    for mu in (0.1, 0.3, 0.5):
        pool = sorted(d["net_id"] for d in nets if float(d["mu"]) == mu)
        out += [("fresh1", n) for n in random.Random("fresh10-%s" % mu).sample(pool, 4)]
    seen = set()
    for d in datasets.list_networks("fresh5"):
        if d["on"] not in seen:
            seen.add(d["on"])
            out.append(("fresh5", d["net_id"]))
    out += [("fresh10", d["net_id"]) for d in datasets.list_networks("fresh10")]
    return out


def covers(g, prof, tree, cfg):
    import dotccm
    from dotccm import competitive, cpoisson
    from dotccm.ccm import CCM
    out = {}
    _, cover, cores = dotccm.phase_one_cover(g, prof, tree, cfg)
    final, adds, _, _ = dotccm.phase_two(g, cover, cores, cfg)
    out["v3"] = (cover, final, adds)
    c = dict(cfg, tau_m=TAU)
    _, cover, cores = dotccm.phase_one_cover(g, prof, tree, c)
    final, adds, _, _ = dotccm.phase_two(g, cover, cores, c)
    out["v3t"] = (cover, final, adds)
    out["pre"] = (cover, [set(x) for x in cover], [])
    model = CCM(g)
    law = cpoisson.make_law(g, model, "gamma")
    P = cpoisson.node_core_pvalues(g, cores, model, "cpoisson", law)[0]
    member, share = competitive.shares(g, model, cover)
    acc = {"E": competitive.accept_bh(P, share, member, T_BH), "M": competitive.accept(P, share, member, T_PROD),
           "bh": (competitive.bh_adjusted(P, member) <= Q_BH) & ~member}
    for k, A in acc.items():
        add = [(model.nodes[i], int(j)) for i, j in zip(*np.nonzero(A))]
        fin = [set(x) for x in cover]
        for u, j in add:
            fin[j].add(u)
        out[k] = (cover, fin, add)
    return out


def run_one(dataset, net_id):
    S.preload_native_libs()
    import dotccm
    cfg = dotccm.load_config()
    t0 = time.time()
    g0, truth = datasets.load(dataset, net_id)
    g = dotccm.canonical_graph(g0)
    prof, _, tree, _ = dotccm.phase_one(g, cfg)
    t1 = time.time() - t0
    tr = [set(c) for c in truth]
    for name, (cover, final, adds) in covers(g, prof, tree, cfg).items():
        fin = sorted(sorted(int(x) for x in s) for s in final if s)
        rec = {"status": "ok", "dataset": dataset, "net_id": net_id, "variant": name, "cover": fin, "added": len(adds),
               "false_adds": phase2.false_adds(tr, [set(x) for x in cover], adds) if adds else 0, "K": len(cover),
               "phase_one_seconds": t1, "seconds": time.time() - t0}
        jobs.write_json(path(dataset, name, net_id), rec)
    S.check_local_modules()
    print("[DONE] %s %s" % (dataset, net_id))


def run_null(dataset, net_id):
    S.preload_native_libs()
    import dotccm
    from dotccm.ccm import CCM
    cfg = dotccm.load_config()
    g = dotccm.canonical_graph(datasets.load(dataset, net_id)[0])
    h = dotccm.canonical_graph(null.null_graph(CCM(g), np.random.default_rng(SEED)))
    prof, _, tree, _ = dotccm.phase_one(h, cfg)
    n = h.number_of_nodes()
    rec = {"status": "ok", "dataset": dataset, "net_id": net_id, "seed": SEED, "n_nodes": n, "variants": {}}
    for name, (cover, _, adds) in covers(h, prof, tree, cfg).items():
        rec["variants"][name] = {"added": len(adds), "nodes": len({u for u, _ in adds}) / n, "K": len(cover)}
    S.check_local_modules()
    jobs.write_json(null_path(dataset, net_id), rec)
    print("[DONE] null %s %s" % (dataset, net_id))


def score(workers):
    js = [(ds, p.parent.name, p.stem, str(p)) for ds in NETS for p in sorted((RAW / ds).glob("*/*.json"))]
    rows = []
    with Pool(workers) as pool:
        for rs in pool.imap_unordered(rescore.one, js):
            rows += rs
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    rows.sort(key=lambda r: (r["dataset"], r["method"], r["net_id"], r.get("convention", "")))
    with (OUT / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["status"] != "ok"]
    print("Đã ghi %s (%d dòng, %d không ok)" % (OUT / "scores.csv", len(rows), len(bad)))


def done(dataset, net_id):
    return all(jobs.read_ok(path(dataset, v, net_id)) for v in VARIANTS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--large-workers", type=int, default=6)
    ap.add_argument("--time-limit", type=int, default=172800)
    ap.add_argument("--xl", action="store_true", help="thêm null N = 10000 (mô tả)")
    a = ap.parse_args(argv)
    todo = [("net", ds, d["net_id"]) for ds in NETS for d in datasets.list_networks(ds) if not done(ds, d["net_id"])]
    todo += [("null", ds, n) for ds, n in null_networks() if (a.xl or ds != "fresh10") and not jobs.read_ok(null_path(ds, n))]
    todo.sort(key=lambda j: (j[1] == "fresh1", j[0] != "null"))
    jobs.run("experiments.explore_scale", todo, workers=a.workers, name="explore_scale", time_limit=a.time_limit,
             log_of=lambda j: S.LOGS / "explore" / "scale" / j[1] / ("%s_%s.log" % (j[0], j[2])),
             heavy=lambda j: j[1] != "fresh1", large_workers=a.large_workers)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "one":
        (run_null if sys.argv[2] == "null" else run_one)(*sys.argv[3:])
    elif sys.argv[1:2] == ["score"]:
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        main()
