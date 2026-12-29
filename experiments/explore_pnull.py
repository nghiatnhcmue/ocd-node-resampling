# E31 (DEV_E31_E33.md): null một phần. Giữ các cạnh giữa các đỉnh ngoài F, rút lại từ CCM(g) mọi cặp có một đầu trong F:
# đỉnh thuộc F không có cộng đồng, các đỉnh khác giữ nguyên cấu trúc. Mọi mức thuộc lớp thêm cho đỉnh của F là sai.
#   python3 -m experiments.explore_pnull run <bộ>
#   python3 -m experiments.explore_pnull report <bộ>
from __future__ import annotations

import argparse
import statistics
import sys
import zlib

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import explore_audit, explore_post as P

OUT = S.RESULTS / "explore" / "pnull"
FRACS = ("0.2", "0.5")
SEED = 41000


def path(ds, method, frac, net_id):
    return OUT / ds / method / frac / ("%s.json" % net_id)


def nets(ds):
    return [d["net_id"] for d in datasets.list_networks(ds) if int(d["replicate"]) == 1]


def partial_null(g, frac, rng):
    import dotccm
    import networkx as nx
    from dotccm.ccm import CCM
    model = CCM(g)
    n = len(model.nodes)
    inF = np.zeros(n, dtype=bool)
    inF[rng.choice(n, size=int(round(frac * n)), replace=False)] = True
    h = nx.Graph()
    h.add_nodes_from(model.nodes)
    h.add_weighted_edges_from((u, v, w) for u, v, w in g.edges(data="weight") if not (inF[model.idx[u]] or inF[model.idx[v]]))
    for i in range(n - 1):
        j = np.arange(i + 1, n)
        if not inF[i]:
            j = j[inF[j]]
        if not j.size:
            continue
        p = np.minimum(1.0, model.d[i] * model.d[j] / model.dT)
        hit = rng.random(j.size) < p
        if not hit.any():
            continue
        jj = j[hit]
        f = model.s[i] * model.s[jj] / model.sT / p[hit]
        z = rng.gamma(1.0 / model.kappa, model.kappa, size=jj.size) if model.kappa > 0 else np.ones(jj.size)
        h.add_weighted_edges_from((model.nodes[i], model.nodes[k], float(w)) for k, w in zip(jj, f * z))
    return dotccm.canonical_graph(h), {model.nodes[i] for i in np.nonzero(inF)[0]}


def run_one(ds, net_id, method, frac):
    S.preload_native_libs()
    import dotccm
    g0, truth = datasets.load(ds, net_id)
    g = dotccm.canonical_graph(g0)
    h, F = partial_null(g, float(frac), np.random.default_rng([SEED, zlib.crc32(net_id.encode()), int(float(frac) * 100)]))
    t0 = jobs.clock()
    cover = explore_audit.detect(method, h)
    sc = P.all_scores(h, cover)
    th, info = P.calibrate(h, method)
    tr = [set(c) - F for c in truth]
    inside = {u for c in cover for u in c}
    rec = {"status": "ok", "dataset": ds, "net_id": net_id, "method": method, "frac": float(frac), "n": h.number_of_nodes(),
           "F": sorted(F), "cover": [sorted(c) for c in cover], "K": len(cover), "kept": len(sc["keep"]) if sc else 0,
           "F_in_cover": len(F & inside) / len(F), "thresholds": {k: (v if np.isfinite(v) else None) for k, v in th.items()},
           "calibration": info, "rules": {}, "seconds": jobs.clock() - t0}
    if sc:
        top = sc["C"].max(1)
        rec["top_F"] = [float(x) for u, x in zip(sc["nodes"], top) if u in F and np.isfinite(x)]
    for rule in P.RULES:
        _, adds = P.apply(sc, cover, rule, P.thresholds(th, rule))
        out = [(u, j) for u, j in adds if u not in F]
        _, wrong = P.false_adds(tr, [c - F for c in cover], out)
        rec["rules"][rule] = {"added": len(adds), "F_nodes": len({u for u, _ in adds if u in F}) / len(F),
                              "F_added": len(adds) - len(out), "out_added": len(out), "out_false": wrong}
    S.check_local_modules()
    jobs.write_json(path(ds, method, frac, net_id), rec)
    print("[DONE] %s %s %s %s %s" % (ds, net_id, method, frac, " ".join("%s %.3f" % (k, v["F_nodes"]) for k, v in rec["rules"].items())))


def run(a):
    todo = [(a.set, n, m, f) for n in nets(a.set) for m in P.MAIN for f in FRACS if not jobs.read_ok(path(a.set, m, f, n))]
    todo.sort(key=lambda j: j[3])
    return jobs.run("experiments.explore_pnull", todo, workers=a.workers, name="explore_pnull_%s" % a.set, time_limit=14400,
                    on_fail=lambda j, rc, s: jobs.failure(path(j[0], j[2], j[3], j[1]), rc, s, 14400, net_id=j[1], method=j[2]),
                    log_of=lambda j: S.LOGS / "explore" / "pnull" / ("%s.log" % "_".join(j)))


def table(ds):
    R = []
    for f in FRACS:
        R += ["F = %s" % f, "", "| Thuật toán | mạng | F trong phủ gốc | " + " | ".join(P.RULES) + " | t* C |",
              "|---" * (len(P.RULES) + 4) + "|"]
        for m in P.MAIN:
            rs = [r for n in nets(ds) if (r := jobs.read_ok(path(ds, m, f, n)))]
            if not rs:
                continue
            cells = []
            for k in P.RULES:
                xs = [r["rules"][k]["F_nodes"] for r in rs]
                a = sum(r["rules"][k]["out_added"] for r in rs)
                b = sum(r["rules"][k]["out_false"] for r in rs)
                cells.append("%.3f (%.3f) / %s" % (statistics.mean(xs), max(xs), "%.2f" % (b / a) if a else "-"))
            t = [r["thresholds"]["C"] for r in rs if r["thresholds"]["C"] is not None]
            R.append("| %s | %d | %.2f | %s | %s |" % (m, len(rs), statistics.mean(r["F_in_cover"] for r in rs), " | ".join(cells),
                                                      "%.2f" % statistics.median(t) if t else "∞"))
        R.append("")
    return R


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("set")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a)
    print("\n".join(table(a.set)))


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "one":
        run_one(*sys.argv[2:])
    else:
        main()
