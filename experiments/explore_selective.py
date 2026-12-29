# E5 (results/explore/PLAN_E5.md): kiểm định tập nhỏ sau chọn lọc. Phần null dựng lại đồ thị null rep 0 của E4 (cùng
# seed), chạy Pha I v3, lưu cây và max p ngây thơ, có điều kiện của các tập chọn cỡ 2-4. Ngưỡng hiệu chỉnh lấy từ E4.
#   python3 -m experiments.explore_selective
from __future__ import annotations

import argparse
import sys

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import explore_null, null

OUT = S.RESULTS / "explore" / "selective"
REPS = (0,)
ALPHA = 0.05
SIZES = (2, 3, 4)


def path(dataset, net_id, r):
    return OUT / dataset / net_id / ("rep%02d.json" % int(r))


def max_p_by_size(recs):
    out = {k: [] for k in SIZES}
    for r in recs:
        for z, m in zip(r["data"]["small"]["sizes"], r["data"]["small"]["max_p"]):
            if z in out:
                out[z].append(m)
    return out


# phân vị ALPHA (lấy giá trị dưới) của max p trên các tập cỡ k chọn trên null: trên chính các đồ thị đó, tỉ lệ vượt <= ALPHA
def thresholds_from(recs):
    out = {}
    for k, v in max_p_by_size(recs).items():
        v = sorted(v)
        j = int(np.floor(ALPHA * len(v)))
        out[k] = float(v[j - 1]) if j >= 1 else 0.0
    return out


def thresholds(dataset):
    recs = explore_null.load()
    if dataset in datasets.TUNE:
        recs = [r for r in recs if r["dataset"] in datasets.TUNE]
        need = sum(explore_null.REPS[ds] for ds, _ in explore_null.networks() if ds in datasets.TUNE)
    else:
        recs = [r for r in recs if r["dataset"] == dataset]
        need = explore_null.REPS.get(dataset, 0)
    return thresholds_from(recs) if recs and len(recs) == need else None


def run_one(dataset, net_id, r):
    S.preload_native_libs()
    import dotccm
    from dotccm import cpoisson
    from dotccm.ccm import CCM
    from dotccm.selection import select_sets, small_set_pvalues
    r = int(r)
    cfg = dotccm.load_config()
    g = dotccm.canonical_graph(datasets.load(dataset, net_id)[0])
    h = dotccm.canonical_graph(null.null_graph(CCM(g), np.random.default_rng(explore_null.SEED + r)))
    model = CCM(h)
    law = cpoisson.make_law(h, model, "gamma")
    t0 = jobs.clock()
    prof, _, dendrogram, _ = dotccm.phase_one(h, cfg)
    seconds = jobs.clock() - t0
    selected = select_sets(dendrogram, h, cfg["tree_selection"], cfg.get("monotone_heights", False))
    small = [s for s in selected if min(SIZES) <= len(s) <= max(SIZES)]
    naive = small_set_pvalues(h, small, model, law) if small else []
    cond = small_set_pvalues(h, small, model, law, conditional=True) if small else []
    rec = {"dataset": dataset, "net_id": net_id, "status": "ok", "rep": r, "seed": explore_null.SEED + r,
           "clock": "CLOCK_MONOTONIC_RAW", "phase1_seconds": seconds, "n_nodes": h.number_of_nodes(),
           "n_edges": h.number_of_edges(), "n_selected": len(selected), "sizes": [len(s) for s in small],
           "max_p": [float(np.max(p)) for p in naive], "max_p_cond": [float(np.max(p)) for p in cond],
           "leaves": [int(x) for x in prof.nodes],
           "merges": [[int(a), int(b), float(x)] for a, b, x in dendrogram.merges]}
    e4 = jobs.read_ok(explore_null.path(dataset, net_id, r))
    if e4:
        old = sorted(m for z, m in zip(e4["data"]["small"]["sizes"], e4["data"]["small"]["max_p"]) if z in SIZES)
        rec["matches_e4"] = len(old) == len(rec["max_p"]) and bool(np.allclose(old, sorted(rec["max_p"]), rtol=1e-9))
    S.check_local_modules()
    jobs.write_json(path(dataset, net_id, r), rec)
    print("[DONE] %s %s rep %d naive %d/%d cond %d matches_e4=%s" % (
        dataset, net_id, r, sum(m <= ALPHA for m in rec["max_p"]), len(small),
        sum(m <= ALPHA for m in rec["max_p_cond"]), rec.get("matches_e4")))


def load():
    return [x for p in sorted(OUT.glob("*/*/rep*.json")) if (x := jobs.read_ok(p))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--time-limit", type=int, default=36000)
    a = ap.parse_args(argv)
    todo = [(ds, n, r) for ds, n in explore_null.networks() if ds in datasets.TUNE for r in REPS]
    todo = [j for j in todo if not jobs.read_ok(path(*j))]

    def failed(job, rc, seconds):
        jobs.failure(path(*job), rc, seconds, a.time_limit, dataset=job[0], net_id=job[1], rep=int(job[2]))
    jobs.run("experiments.explore_selective", todo, workers=a.workers, name="explore_selective",
             time_limit=a.time_limit, on_fail=failed,
             log_of=lambda j: S.LOGS / "explore" / "selective" / j[0] / j[1] / ("rep%02d.log" % int(j[2])))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "one":
        run_one(*sys.argv[2:])
    else:
        main()
