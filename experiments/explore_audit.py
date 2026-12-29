# E7 (results/explore/PLAN_E7.md): sai lệch do dùng dữ liệu hai lần trên sáu thuật toán, đồ thị null của E4.
#   python3 -m experiments.explore_audit
from __future__ import annotations

import argparse
import sys

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import explore_null, explore_selective, null, trees

OUT = S.RESULTS / "explore" / "audit"
METHODS = ("oslom", "clusterone", "infomap", "slpa", "bigclam", "danmf")
BINS = (("2-4", 2, 4), ("5-20", 5, 20), (">20", 21, 10 ** 9))


def path(kind, method, dataset, net_id, r=0):
    return OUT / kind / method / dataset / net_id / ("rep%02d.json" % int(r))


def sources():
    return [(ds, n) for ds, n in explore_null.networks() if ds in datasets.TUNE]


def null_of(dataset, net_id, r):
    import dotccm
    from dotccm.ccm import CCM
    g = dotccm.canonical_graph(datasets.load(dataset, net_id)[0])
    return dotccm.canonical_graph(null.null_graph(CCM(g), np.random.default_rng(explore_null.SEED + int(r))))


def detect(method, g):
    import methods
    return [set(int(x) for x in c) for c in methods.load(method).run(g)[0] if c]


# P[u, C] là p của u với C \ {u}
def measure(h, cover):
    from dotccm import cpoisson
    from dotccm.ccm import CCM
    n = h.number_of_nodes()
    kept = [c for c in cover if 2 <= len(c) <= n / 2]
    rec = {"n_communities": len(cover), "dropped_single": sum(len(c) < 2 for c in cover),
           "dropped_large": sum(len(c) > n / 2 for c in cover), "kept": len(kept), "sizes": [len(c) for c in kept]}
    if not kept:
        return rec
    model = CCM(h)
    law = cpoisson.make_law(h, model, "gamma")
    P, _, E, mem = cpoisson.node_core_pvalues(h, kept, model, "cpoisson", law)
    rec["inside"] = {"n": int(mem.sum()), "rate": float((P[mem] <= 0.05).mean())}
    rec["outside"] = {"n": int((~mem).sum()), "rate": float((P[~mem] <= 0.05).mean())}
    size = np.array(rec["sizes"])
    top = np.array([P[mem[:, j], j].max() for j in range(len(kept))])
    rec["bins"] = {}
    for name, a, b in BINS:
        k = (size >= a) & (size <= b)
        m = mem & k[None, :]
        rec["bins"][name] = {"sets": int(k.sum()), "pass": int((top[k] <= 0.05).sum()), "pairs": int(m.sum()),
                             "inside_hits": int((P[m] <= 0.05).sum())}
    acc = cpoisson.accept(P, E, mem, "node", 0.05) & ~mem
    rec["nodes_with_adds"] = float(acc.any(axis=1).mean())
    return rec


def run_source(method, dataset, net_id):
    S.preload_native_libs()
    import dotccm
    g = dotccm.canonical_graph(datasets.load(dataset, net_id)[0])
    cover = detect(method, g)
    jobs.write_json(path("source", method, dataset, net_id), {"status": "ok", "method": method, "dataset": dataset,
                                                              "net_id": net_id, "cover": [sorted(c) for c in cover]})
    print("[DONE] source %s %s %s %d" % (method, dataset, net_id, len(cover)))


def run_null(method, dataset, net_id, r):
    S.preload_native_libs()
    h = null_of(dataset, net_id, r)
    rec = {"status": "ok", "method": method, "dataset": dataset, "net_id": net_id, "rep": int(r)}
    if method == "dotccm":
        import dotccm
        from dotccm.diffusion import Profiles
        cfg = dotccm.load_config()
        prof = Profiles(h, cfg["alpha"], cfg["eps"], cfg["s_max"])
        _, data, _ = dotccm.phase_one_cover(h, prof, trees.dendrogram(
            jobs.read_ok(explore_selective.path(dataset, net_id, r)), prof), cfg)
        data = [set(int(x) for x in c) for c in data if c]
        fixed = [set(c) for c in trees.load(dataset, net_id)["variants"]["on"]["pre_cover"] if c]
    else:
        data = detect(method, h)
        fixed = [set(c) for c in jobs.read_ok(path("source", method, dataset, net_id))["cover"]]
    rec["data"], rec["fixed"] = measure(h, data), measure(h, fixed)
    S.check_local_modules()
    jobs.write_json(path("null", method, dataset, net_id, r), rec)
    print("[DONE] null %s %s %s %s kept %d" % (method, dataset, net_id, r, rec["data"]["kept"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--time-limit", type=int, default=7200)
    a = ap.parse_args(argv)

    def failed(job, rc, seconds):
        kind, m, ds, n = job[:4]
        jobs.failure(path(kind, m, ds, n, job[4] if len(job) > 4 else 0), rc, seconds, a.time_limit,
                     method=m, dataset=ds, net_id=n)

    def go(todo, name):
        todo = [j for j in todo if not jobs.read_ok(path(*j))]
        jobs.run("experiments.explore_audit", todo, workers=a.workers, name=name, time_limit=a.time_limit,
                 on_fail=failed, log_of=lambda j: S.LOGS / "explore" / "audit" / "_".join(str(x) for x in j[:2]) / (
                     "%s_%s.log" % (j[3], j[4] if len(j) > 4 else "src")))
    go([("source", m, ds, n) for m in METHODS for ds, n in sources()], "explore_audit_src")
    go([("null", "dotccm", ds, n, 0) for ds, n in sources()] +
       [("null", m, ds, n, r) for m in METHODS for ds, n in sources() for r in range(explore_null.REPS[ds])
        if jobs.read_ok(path("source", m, ds, n))], "explore_audit")


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "one":
        (run_source if sys.argv[2] == "source" else run_null)(*sys.argv[3:])
    else:
        main()
