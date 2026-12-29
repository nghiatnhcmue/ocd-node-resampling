# E9 (results/explore/PLAN_E9.md): Pha II cạnh tranh và các mốc đối chiếu trên cây Pha I đã lưu.
#   python3 -m experiments.explore_competitive            chạy các mạng còn thiếu và null9
#   python3 -m experiments.explore_competitive score      ghi results/explore/competitive/scores.csv
from __future__ import annotations

import argparse
import csv
import random
import sys
from multiprocessing import Pool

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import null, phase2, rescore, trees

OUT = S.RESULTS / "explore" / "competitive"
RAW = OUT / "raw"
NULL = OUT / "null"
SETS = datasets.LOCKED + datasets.MAIN + (datasets.LARGE,)
SEED = 9100
TAU = 0.2
T = 1.75
NULL_P = 2.5
SHARE = 0.5
VARIANTS = ("M", "pre", "v3", "v3t", "p", "share", "casP", "casPx")
RULES = ("M", "p", "share", "casP", "casPx")


def path(dataset, variant, net_id):
    return RAW / dataset / variant / ("%s.json" % net_id)


def null_path(dataset, net_id):
    return NULL / dataset / ("%s.json" % net_id)


def null_networks():
    out = []
    for ds in datasets.LOCKED:
        nets = datasets.list_networks(ds)
        for mu in (0.1, 0.3, 0.5):
            pool = sorted(d["net_id"] for d in nets if float(d["mu"]) == mu)
            out += [(ds, n) for n in random.Random("lock9-%s-%s" % (ds, mu)).sample(pool, 2)]
    seen = set()
    for d in datasets.list_networks(datasets.LARGE):
        if d["on"] not in seen:
            seen.add(d["on"])
            out.append((datasets.LARGE, d["net_id"]))
    return out


# điểm P của CAS (arXiv 2501.17817): đuôi nhị thức của số cạnh từ u vào C dưới Chung-Lu, cài lại, chấm với cả cộng đồng
def cas_p(g, model, member):
    from scipy.stats import binom
    M = member.astype(float)
    w = (M.T @ model.d) / model.d.sum()
    hit = np.zeros(member.shape)
    deg = np.zeros(len(model.nodes))
    for u, v in g.edges():
        i, j = model.idx[u], model.idx[v]
        if i == j:
            continue
        hit[i] += M[j]
        hit[j] += M[i]
        deg[i] += 1
        deg[j] += 1
    p = binom.sf(hit - 1, deg[:, None], w[None, :])
    p[hit == 0] = 1.0
    return -np.log10(np.maximum(p, 1e-50))


def rules(g, model, cover, cores):
    from dotccm import competitive, cpoisson
    law = cpoisson.make_law(g, model, "gamma")
    P = cpoisson.node_core_pvalues(g, cores, model, "cpoisson", law)[0]
    member, share = competitive.shares(g, model, cover)
    log_p = competitive.scores(P, 1.0)
    cas = cas_p(g, model, member)
    raw = {"M": competitive.scores(P, share) >= T, "p": log_p >= NULL_P, "share": share >= SHARE,
           "casP": cas >= NULL_P, "casPx": cas * share >= NULL_P}
    return member, {k: A & ~member for k, A in raw.items()}


def covers(g, prof, tree, cfg):
    import dotccm
    from dotccm.ccm import CCM
    model = CCM(g)
    out = {}
    _, cover, cores = dotccm.phase_one_cover(g, prof, tree, cfg)
    final, adds, _, _ = dotccm.phase_two(g, cover, cores, cfg)
    out["v3"] = (cover, final, adds)
    c = dict(cfg, tau_m=TAU)
    _, cover, cores = dotccm.phase_one_cover(g, prof, tree, c)
    final, adds, _, _ = dotccm.phase_two(g, cover, cores, c)
    out["v3t"] = (cover, final, adds)
    out["pre"] = (cover, [set(x) for x in cover], [])
    member, acc = rules(g, model, cover, cores)
    for k in RULES:
        add = [(model.nodes[i], int(j)) for i, j in zip(*np.nonzero(acc[k]))]
        fin = [set(x) for x in cover]
        for u, j in add:
            fin[j].add(u)
        out[k] = (cover, fin, add)
    return out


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
    for name, (cover, final, adds) in covers(g, prof, tree, cfg).items():
        fin = sorted(sorted(int(x) for x in s) for s in final if s)
        rec = {"status": "ok", "dataset": dataset, "net_id": net_id, "variant": name, "cover": fin, "added": len(adds),
               "false_adds": phase2.false_adds(tr, [set(x) for x in cover], adds) if adds else 0, "K": len(cover)}
        if name == "v3" and ref:
            rec["matches_v3"] = fin == sorted(sorted(int(x) for x in s) for s in ref["configs"][phase2.V3]["cover"])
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
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--time-limit", type=int, default=36000)
    ap.add_argument("--no-null", action="store_true")
    a = ap.parse_args(argv)
    todo = [("net", ds, d["net_id"]) for ds in a.sets for d in datasets.list_networks(ds)
            if trees.load(ds, d["net_id"]) and not done(ds, d["net_id"])]
    if not a.no_null:
        todo += [("null", ds, n) for ds, n in null_networks() if not jobs.read_ok(null_path(ds, n))]
    todo.sort(key=lambda j: (j[1] != datasets.LARGE, j[0] != "null"))
    jobs.run("experiments.explore_competitive", todo, workers=a.workers, name="explore_competitive",
             time_limit=a.time_limit, log_of=lambda j: S.LOGS / "explore" / "competitive" / j[1] / ("%s_%s.log" % (j[0], j[2])),
             heavy=lambda j: j[1] == datasets.LARGE, large_workers=2)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "one":
        (run_null if sys.argv[2] == "null" else run_one)(*sys.argv[3:])
    elif sys.argv[1:2] == ["score"]:
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        main()
