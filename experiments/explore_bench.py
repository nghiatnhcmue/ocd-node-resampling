# E12 (results/explore/PLAN_E12.md): Pha II của E10 trên tập khóa, BM1-BM3, N = 5000, dùng cây Pha I đã lưu và null của E9.
#   python3 -m experiments.explore_bench            chạy các mạng và null còn thiếu
#   python3 -m experiments.explore_bench score      ghi results/explore/bench/scores.csv
from __future__ import annotations

import argparse
import csv
import sys
from multiprocessing import Pool

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import explore_competitive as e9
from experiments import explore_scale as e10
from experiments import null, phase2, rescore, trees

OUT = S.RESULTS / "explore" / "bench"
RAW = OUT / "raw"
NULL = OUT / "null"
SETS = e9.SETS
SEED = e9.SEED
VARIANTS = e10.VARIANTS
SAME_AS_E9 = ("v3", "v3t", "pre", "M")


def path(dataset, variant, net_id):
    return RAW / dataset / variant / ("%s.json" % net_id)


def null_path(dataset, net_id):
    return NULL / dataset / ("%s.json" % net_id)


def run_one(dataset, net_id):
    S.preload_native_libs()
    import dotccm
    from dotccm.diffusion import Profiles
    cfg = dotccm.load_config()
    g0, truth = datasets.load(dataset, net_id)
    g = dotccm.canonical_graph(g0)
    prof = Profiles(g, cfg["alpha"], cfg["eps"], cfg["s_max"])
    tree = trees.dendrogram(trees.load(dataset, net_id), prof)
    ref = jobs.read_ok(phase2.path(dataset, net_id))
    tr = [set(c) for c in truth]
    for name, (cover, final, adds) in e10.covers(g, prof, tree, cfg).items():
        fin = sorted(sorted(int(x) for x in s) for s in final if s)
        rec = {"status": "ok", "dataset": dataset, "net_id": net_id, "variant": name, "cover": fin, "added": len(adds),
               "false_adds": phase2.false_adds(tr, [set(x) for x in cover], adds) if adds else 0, "K": len(cover)}
        if name == "v3" and ref:
            rec["matches_v3"] = fin == sorted(sorted(int(x) for x in s) for s in ref["configs"][phase2.V3]["cover"])
        old = jobs.read_ok(e9.path(dataset, name, net_id)) if name in SAME_AS_E9 else None
        if old:
            rec["matches_e9"] = fin == old["cover"]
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
    for name, (cover, _, adds) in e10.covers(h, prof, tree, cfg).items():
        rec["variants"][name] = {"added": len(adds), "nodes": len({u for u, _ in adds}) / n, "K": len(cover)}
    old = jobs.read_ok(e9.null_path(dataset, net_id))
    if old:
        rec["matches_e9"] = all(old["variants"][v] == rec["variants"][v] for v in SAME_AS_E9)
    S.check_local_modules()
    jobs.write_json(null_path(dataset, net_id), rec)
    print("[DONE] null %s %s matches_e9=%s" % (dataset, net_id, rec.get("matches_e9")))


def score(workers):
    js = [(ds, p.parent.name, p.stem, str(p)) for ds in SETS for p in sorted((RAW / ds).glob("*/*.json"))]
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
    ap.add_argument("--large-workers", type=int, default=2)
    ap.add_argument("--time-limit", type=int, default=72000)
    a = ap.parse_args(argv)
    todo = [("net", ds, d["net_id"]) for ds in SETS for d in datasets.list_networks(ds)
            if trees.load(ds, d["net_id"]) and not done(ds, d["net_id"])]
    todo += [("null", ds, n) for ds, n in e9.null_networks() if not jobs.read_ok(null_path(ds, n))]
    todo.sort(key=lambda j: (j[1] != datasets.LARGE, j[0] != "null"))
    jobs.run("experiments.explore_bench", todo, workers=a.workers, name="explore_bench", time_limit=a.time_limit,
             log_of=lambda j: S.LOGS / "explore" / "bench" / j[1] / ("%s_%s.log" % (j[0], j[2])),
             heavy=lambda j: j[1] == datasets.LARGE, large_workers=a.large_workers)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "one":
        (run_null if sys.argv[2] == "null" else run_one)(*sys.argv[3:])
    elif sys.argv[1:2] == ["score"]:
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        main()
