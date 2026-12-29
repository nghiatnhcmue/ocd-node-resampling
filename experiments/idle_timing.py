"""Single-threaded timing benchmark, run on an idle machine.

Measures four clean components per (dataset, network, method) without OSLOM-R overhead:
  - base_s: runtime of base detector A(G)
  - score_s: runtime of one scoring pass P.all_scores(g, cover)
  - calib_seq_s: sum of 5 NR calibration fold runtimes (redraw + detect + all_scores)
  - calib_par_s: max of the 5 fold runtimes (5-core parallel estimate)

Usage:
    python3 -m experiments.idle_timing [--dry-run] [--sets fresh3 ego_tw test2_n5000]
"""
from __future__ import annotations

import argparse
import os
import platform
import statistics
from pathlib import Path

import settings as S  # phải nạp trước numpy: settings đặt số luồng BLAS/OpenMP = 1

import numpy as np

from bench import datasets, jobs
from experiments import explore_final as FN, explore_fold as F, explore_post as P

OUT = S.RESULTS / "explore" / "final" / "timing_idle"
SUMMARY = S.RESULTS / "explore" / "final" / "timing_idle.json"
DEFAULT_SETS = ("fresh3", "ego_tw", "test2_n5000")
# ten Twitter networks drawn once at random and then fixed
TWITTER_NETS = ("tw_002", "tw_005", "tw_012", "tw_014", "tw_018", "tw_046", "tw_052", "tw_055", "tw_075", "tw_094")


def select_nets(ds: str) -> list[str]:
    nets = datasets.list_networks(ds)
    if ds == "fresh3":
        return sorted(
            d["net_id"]
            for d in nets
            if int(d["replicate"]) == 1 and (int(d["on"]), str(d["om"])) in ((0, ""), (200, "2"))
        )
    if ds == "ego_tw":
        return list(TWITTER_NETS)
    return sorted(d["net_id"] for d in nets)


def path_of(ds: str, method: str, net_id: str) -> Path:
    return OUT / ds / method / ("%s.json" % net_id)


def host_info() -> dict:
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    ram_gib = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gib = round(kb / (1024 * 1024), 1)
                break
    return {
        "cpu": cpu,
        "ram_gib": ram_gib,
        "os": "%s %s" % (platform.system(), platform.release()),
        "python": platform.python_version(),
        "threads": 1,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
    }


def measure_one(ds: str, net_id: str, method: str) -> dict:
    p = path_of(ds, method, net_id)
    cached = jobs.read_ok(p)
    if cached is not None:
        return cached

    S.preload_native_libs()
    g, _, _ = FN.graph_of("net", ds, net_id)
    n = g.number_of_nodes()

    t0 = jobs.clock()
    cover, err = FN.detect(method, g)
    base_s = jobs.clock() - t0

    t0 = jobs.clock()
    _ = P.all_scores(g, cover)
    score_s = jobs.clock() - t0

    rng = np.random.default_rng(F.SEED)
    part = rng.permutation(n) % F.FOLDS
    fold_s = []
    for f in range(F.FOLDS):
        t_f0 = jobs.clock()
        h = F.redraw(g, part == f, rng)
        c_f, _ = FN.detect(method, h)
        _ = P.all_scores(h, c_f)
        fold_s.append(jobs.clock() - t_f0)

    calib_seq_s = sum(fold_s)
    calib_par_s = max(fold_s)
    rec = {
        "status": "ok",
        "dataset": ds,
        "net_id": net_id,
        "method": method,
        "n": n,
        "m": g.number_of_edges(),
        "detector_error": err,
        "base_s": base_s,
        "score_s": score_s,
        "fold_s": fold_s,
        "calib_seq_s": calib_seq_s,
        "calib_par_s": calib_par_s,
        "total_seq_s": base_s + score_s + calib_seq_s,
        "total_par_s": base_s + score_s + calib_par_s,
    }
    S.check_local_modules()
    jobs.write_json(p, rec)
    print(
        "[TIMING]",
        ds,
        net_id,
        method,
        "base=%.2fs score=%.2fs calib_seq=%.2fs calib_par=%.2fs" % (base_s, score_s, calib_seq_s, calib_par_s),
        flush=True,
    )
    return rec


def _med_iqr(xs: list[float]) -> dict:
    s = sorted(xs)
    q = statistics.quantiles(s, n=4, method="inclusive") if len(s) >= 2 else [s[0], s[0], s[0]]
    return {"median": statistics.median(s), "iqr": [q[0], q[2]]}


def aggregate(sets: tuple[str, ...]) -> dict:
    summary = {"status": "ok", "host": host_info(), "sets": {}}
    fields = ("base_s", "score_s", "calib_seq_s", "calib_par_s", "total_seq_s", "total_par_s")
    for ds in sets:
        nets = select_nets(ds)
        ds_out = {}
        for m in FN.MAIN:
            recs = [jobs.read_ok(path_of(ds, m, n)) for n in nets]
            recs = [r for r in recs if r is not None]
            if not recs:
                continue
            entry = {"n_nets": len(recs)}
            for k in fields:
                entry[k] = _med_iqr([float(r[k]) for r in recs])
            ds_out[m] = entry
        summary["sets"][ds] = ds_out
    jobs.write_json(SUMMARY, summary)
    print("Wrote", SUMMARY, flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sets", nargs="+", default=list(DEFAULT_SETS))
    a = ap.parse_args(argv)
    sets = tuple(a.sets)
    total = 0
    for ds in sets:
        nets = select_nets(ds)
        print("%s: %d networks x %d methods = %d runs" % (ds, len(nets), len(FN.MAIN), len(nets) * len(FN.MAIN)))
        for nid in nets:
            print("  -", nid)
        total += len(nets) * len(FN.MAIN)
    print("Total single-threaded timing runs:", total)
    if a.dry_run:
        return
    for ds in sets:
        nets = select_nets(ds)
        for m in FN.MAIN:
            for nid in nets:
                measure_one(ds, nid, m)
    aggregate(sets)


if __name__ == "__main__":
    main()
