# E4 (results/explore/PLAN_E4.md): dùng dữ liệu hai lần có làm sai lệch kiểm định không. Trên đồ thị null h sinh từ CCM
# đã khớp của mạng gốc, so tập và lõi lấy từ mạng gốc (cố định, độc lập với h) với tập và lõi do Pha I v3 tìm trên chính h.
# Trên h mọi tập nhỏ vượt kiểm định và mọi mức thuộc thêm đều sai.
#   python3 -m experiments.explore_null
from __future__ import annotations

import argparse
import random
import sys

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import null, trees

OUT = S.RESULTS / "explore" / "null"
SEED = 7100
REPS = {"tune1": 5, "tune2": 5, datasets.PPI_DEV: 2}
QS = (0.01, 0.05, 0.1)
ALPHAS = (0.01, 0.05)
TEST = {"below": 5, "q": 0.05}
VARIANTS = (("v3", {}), ("m5_test", {"small_test": TEST}), ("m3_test", {"min_comm_size": 3, "small_test": TEST}))


def networks():
    out = []
    for ds in datasets.TUNE:
        nets = datasets.list_networks(ds)
        for mu in (0.1, 0.3, 0.5):
            pool = sorted(d["net_id"] for d in nets if float(d["mu"]) == mu)
            out += [(ds, n) for n in random.Random("%s-%s" % (ds, mu)).sample(pool, 2)]
    return out + [(datasets.PPI_DEV, "biogrid")]


def path(dataset, net_id, r):
    return OUT / dataset / net_id / ("rep%02d.json" % int(r))


def small_tests(h, sets, model, law):
    from dotccm import cpoisson
    from dotccm.selection import small_set_pvalues
    small = [s for s in sets if len(s) < TEST["below"]]
    pvs = small_set_pvalues(h, small, model, law) if small else []
    return {"n": len(small), "sizes": [len(s) for s in small],
            "max_p": [float(np.max(p)) for p in pvs],
            "passed": int(sum(bool(cpoisson.bh_mask(p, TEST["q"]).all()) for p in pvs))}


def phase2_counts(h, cover, cores, model):
    import dotccm
    from dotccm import cpoisson
    member = np.zeros((len(model.nodes), len(cores)), dtype=bool)
    for c, com in enumerate(cover):
        for u in com:
            member[model.idx[u], c] = True
    P, _, E, in_core, _ = dotccm.phase_two_pvalues(h, cores, {"phase2_pvalue": "cpoisson", "phase2_xi": "gamma"}, model)
    pf = P[~in_core]
    out = {"n_cores": len(cores), "n_pairs": int(pf.size), "rates": {str(a): float((pf <= a).mean()) for a in ALPHAS},
           "adds": {}, "nodes_with_adds": {}}
    for q in QS:
        acc = cpoisson.accept(P, E, in_core, "node", q) & ~member
        out["adds"][str(q)] = int(acc.sum())
        out["nodes_with_adds"][str(q)] = int(acc.any(axis=1).sum())
    return out


def run_one(dataset, net_id, r):
    S.preload_native_libs()
    import dotccm
    from dotccm import cpoisson
    from dotccm.ccm import CCM
    from dotccm.diffusion import Profiles
    from dotccm.selection import select_sets
    r = int(r)
    cfg = dotccm.load_config()
    g = dotccm.canonical_graph(datasets.load(dataset, net_id)[0])
    t0 = jobs.clock()
    tree = trees.load(dataset, net_id)
    prof0 = Profiles(g, cfg["alpha"], cfg["eps"], cfg["s_max"])
    fixed_sets = select_sets(trees.dendrogram(tree, prof0), g, cfg["tree_selection"], cfg.get("monotone_heights", False))
    fixed_cover = [set(c) for c in tree["variants"]["on"]["pre_cover"]]
    fixed_cores = [set(c) for c in tree["variants"]["on"]["cores"]]
    h = dotccm.canonical_graph(null.null_graph(CCM(g), np.random.default_rng(SEED + r)))
    model = CCM(h)
    law = cpoisson.make_law(h, model, "gamma")
    rec = {"dataset": dataset, "net_id": net_id, "status": "ok", "rep": r, "seed": SEED + r, "n_nodes": len(model.nodes),
           "n_edges": h.number_of_edges(), "kappa": model.kappa, "clock": "CLOCK_MONOTONIC_RAW"}
    rec["fixed"] = {"small": small_tests(h, fixed_sets, model, law),
                    "phase2": phase2_counts(h, fixed_cover, fixed_cores, model)}
    t1 = jobs.clock()
    prof, _, dendrogram, _ = dotccm.phase_one(h, cfg)
    rec["phase1_seconds"] = jobs.clock() - t1
    selected = select_sets(dendrogram, h, cfg["tree_selection"], cfg.get("monotone_heights", False))
    rec["data"] = {"n_selected": len(selected), "small": small_tests(h, selected, model, law)}
    for name, change in VARIANTS:
        c = dict(cfg, **change)
        _, cover, cores = dotccm.phase_one_cover(h, prof, dendrogram, c)
        rec["data"][name] = phase2_counts(h, cover, cores, model)
    rec["seconds"] = jobs.clock() - t0
    S.check_local_modules()
    jobs.write_json(path(dataset, net_id, r), rec)
    print("[DONE] %s %s rep %d small %d/%d adds %d" % (dataset, net_id, r, rec["data"]["small"]["passed"],
                                                      rec["data"]["small"]["n"], rec["data"]["v3"]["adds"]["0.05"]))


def load():
    return [x for p in sorted(OUT.glob("*/*/rep*.json")) if (x := jobs.read_ok(p))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--time-limit", type=int, default=36000)
    a = ap.parse_args(argv)
    todo = [(ds, n, r) for ds, n in networks() for r in range(REPS[ds])]
    todo = [j for j in todo if not jobs.read_ok(path(*j))]

    def failed(job, rc, seconds):
        jobs.failure(path(*job), rc, seconds, a.time_limit, dataset=job[0], net_id=job[1], rep=int(job[2]))
    jobs.run("experiments.explore_null", todo, workers=a.workers, name="explore_null", time_limit=a.time_limit,
             log_of=lambda j: S.LOGS / "explore" / "null" / j[0] / j[1] / ("rep%02d.log" % int(j[2])),
             heavy=lambda j: j[0] == datasets.PPI_DEV, large_workers=2, on_fail=failed)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "one":
        run_one(*sys.argv[2:])
    else:
        main()
