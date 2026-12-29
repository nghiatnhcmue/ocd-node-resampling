# Gói 6 (results/q1/PLAN_G6.md): thời gian thật với 1 và 5 nhân, bộ nhớ, FAR ở N = 5000 và 10000.
#   python3 -m experiments.q1_scale far              FAR, tối đa 2 việc cùng lúc
#   python3 -m experiments.q1_scale time <nhóm ...>  chỉ chạy khi máy rảnh; nhóm: calm paper fast5 fast10 dot
#   python3 -m experiments.q1_scale score | report
from __future__ import annotations

import settings as S

import argparse
import multiprocessing as mp
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bench import datasets, jobs
from experiments import explore_calib as CAL, explore_final as FN, explore_fold as FO, explore_post as P, q1_common as Q, q1_ext as X

OUT = Q.OUT / "raw" / "g6"
SIZES = (("1.000", (("fresh1", (1, 2, 3)),)), ("5.000", (("fresh5", (1, 2, 3)),)), ("10.000", (("fresh10", (1,)), ("scale10", (2, 3)))))
CORES = (0, 2, 4, 6, 8)        # năm nhân vật lý
WATCH = "10,11"                # tiến trình canh bộ nhớ chạy ở nhân thứ sáu
GUARD_MB = 1200                # còn ít hơn mức này thì dừng việc, để WSL không sập
LIMIT = 21600
FN_RUNS = {"fresh5": 2, "fresh10": 0, "scale10": 0}


# (N, bộ, mạng): µ = 0,3, 10% đỉnh chồng lấn, om = 2
def scale_nets():
    out = []
    for name, parts in SIZES:
        for ds, reps in parts:
            for d in datasets.list_networks(ds):
                n = 1000 if ds == "fresh1" else 5000 if ds == "fresh5" else 10000
                if (float(d["mu"]), float(d["mu_w"])) == (0.3, 0.3) and int(d["on"]) == n // 10 and str(d["om"]) == "2" and int(d["replicate"]) in reps:
                    out.append((name, ds, d["net_id"]))
    return out


def paper_nets():
    from experiments import idle_timing as HT
    return [(ds, n) for ds in HT.DEFAULT_SETS for n in HT.select_nets(ds)]


def path(impl, mode, ds, method, net_id):
    return OUT / "time" / impl / mode / ds / method / ("%s.json" % net_id)


# ---------------------------------------------------------------- một lượt đo
def cover_of(method, g):
    if method == "dotccm":
        from experiments import q1_dotccm as D
        return D.dot(g, D.config())[0]["P1"], None
    c, e, _ = X.detect(method, g)
    return c, e


def grade(impl, h, cover, mask=None):
    return P.all_scores(h, cover) if impl == "paper" else Q.fast_scores(h, cover, rows=mask)


def one_fold(impl, h, mask, method):
    t0 = jobs.clock()
    cover, err = cover_of(method, h)
    t1 = jobs.clock()
    sc = grade(impl, h, cover, mask)
    return {"detect": t1 - t0, "score": jobs.clock() - t1, "error": err, "size": int(mask.sum()), "kept": len(sc["keep"]) if sc else 0,
            "tops": [float(v) for v in sc["C"].max(1)[mask] if v >= X.KEEP] if sc else []}


_WORK = {}


def _pinned(f, out, slots):
    core = slots.get()
    os.sched_setaffinity(0, {core})
    try:
        w = _WORK
        out.put((f, one_fold(w["impl"], w["graphs"][f][1], w["graphs"][f][0], w["method"])))
    except BaseException as e:
        out.put((f, {"crash": "%s: %s" % (type(e).__name__, e)}))
    finally:
        slots.put(core)


# mode: seq (một nhân) hoặc par<W> (W tiến trình, mỗi tiến trình một nhân vật lý). Các đồ thị phần rút tuần tự như NR nên hai cách cho cùng kết quả
def run_time(impl, mode, ds, net_id, method):
    S.preload_native_libs()
    g = FN.graph_of("net", ds, net_id)[0]
    os.sched_setaffinity(0, {CORES[0]})
    t = [jobs.clock()]
    cover, err = cover_of(method, g)
    t.append(jobs.clock())
    base = grade(impl, g, cover)
    t.append(jobs.clock())
    rng = np.random.default_rng(FO.SEED)
    part = rng.permutation(len(g)) % FO.FOLDS
    draw, folds = [], []
    if mode == "seq":
        for f in range(FO.FOLDS):
            t0 = jobs.clock()
            h = FO.redraw(g, part == f, rng)
            draw.append(jobs.clock() - t0)
            folds.append(one_fold(impl, h, part == f, method))
    else:
        graphs = []
        for f in range(FO.FOLDS):
            t0 = jobs.clock()
            graphs.append((part == f, FO.redraw(g, part == f, rng)))
            draw.append(jobs.clock() - t0)
        _WORK.update(impl=impl, graphs=graphs, method=method)
        ctx = mp.get_context("fork")
        out, slots = ctx.Queue(), ctx.Queue()
        for c in CORES[:int(mode[3:])]:
            slots.put(c)
        ps = [ctx.Process(target=_pinned, args=(f, out, slots)) for f in range(FO.FOLDS)]
        for p in ps:
            p.start()
        got = dict(out.get() for _ in ps)
        for p in ps:
            p.join()
        folds = [got[f] for f in range(FO.FOLDS)]
        bad = [x["crash"] for x in folds if "crash" in x]
        if bad:
            raise RuntimeError(bad[0])
    t.append(jobs.clock())
    th = Q.threshold(folds, FN.ALPHA, "drop")
    adds = Q.adds_at(base, th)
    ft = Q.adds_at(base, FN.Q05)
    jobs.write_json(path(impl, mode, ds, method, net_id).with_suffix(".part"), {
        "status": "ok", "impl": impl, "mode": mode, "dataset": ds, "net_id": net_id, "method": method, "n": len(g), "m": g.number_of_edges(), "error": err,
        "base": t[1] - t[0], "score": t[2] - t[1], "calib": t[3] - t[2], "total": t[3] - t[0], "draw": draw, "folds": [{k: v for k, v in x.items() if k != "tops"} for x in folds],
        "threshold": Q.fin(th), "cover": [sorted(c) for c in cover] if impl == "fast" else None, "adds": adds if impl == "fast" else len(adds), "ft13": ft if impl == "fast" else len(ft)})
    print("[TIME]", impl, mode, ds, net_id, method, "%.1f s" % (t[3] - t[0]), flush=True)


# ---------------------------------------------------------------- canh bộ nhớ và chạy lần lượt
def pss_mb(root):
    kids, todo, total = {}, [root], 0
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                with open("/proc/%s/stat" % p) as fh:
                    kids.setdefault(int(fh.read().rsplit(")", 1)[1].split()[1]), []).append(int(p))
            except (OSError, IndexError, ValueError):
                pass
    while todo:
        p = todo.pop()
        todo += kids.get(p, [])
        try:
            with open("/proc/%d/smaps_rollup" % p) as fh:
                total += next(int(x.split()[1]) for x in fh if x.startswith("Pss:"))
        except (OSError, StopIteration):
            pass
    return total / 1024


def free_mb():
    with open("/proc/meminfo") as fh:
        return next(int(x.split()[1]) for x in fh if x.startswith("MemAvailable:")) / 1024


def measure(job):
    impl, mode, ds, net_id, method = job
    p = path(*job[:3], method, net_id)
    log = S.LOGS / "q1" / "g6" / ("time_%s.log" % "_".join(job))
    log.parent.mkdir(parents=True, exist_ok=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    start, load = free_mb(), os.getloadavg()[0]
    peak, state, t0 = 0.0, "ok", time.time()
    with log.open("w") as fh:
        q = subprocess.Popen(["taskset", "-c", ",".join(map(str, CORES)), sys.executable, "-m", "experiments.q1_scale", "one", "time", *job], stdout=fh, stderr=subprocess.STDOUT,
                             start_new_session=True, cwd=str(S.ROOT))
        while q.poll() is None:
            peak = max(peak, pss_mb(q.pid))
            if free_mb() < GUARD_MB:
                state = "hết bộ nhớ"
            elif time.time() - t0 > LIMIT:
                state = "quá giờ"
            if state != "ok":
                os.killpg(q.pid, signal.SIGKILL)
                q.wait()
                break
            time.sleep(0.5 if time.time() - t0 < 120 else 2)
    part = p.with_suffix(".part")
    rec = jobs.read_ok(part) if state == "ok" and q.returncode == 0 else None
    mem = {"peak_pss_mb": peak, "free_before_mb": start, "load_before": load}
    X.save(p, dict(rec, **mem) if rec else dict(mem, status=state if state != "ok" else "error", impl=impl, mode=mode, dataset=ds, net_id=net_id, method=method, seconds=time.time() - t0))
    part.unlink(missing_ok=True)
    print(*job, "%.0f s" % (time.time() - t0), "PSS %.0f MB" % peak, state if rec or state != "ok" else "LỖI", flush=True)
    return bool(rec)


def time_jobs(group):
    nets = scale_nets()
    if group == "calm":  # cùng cách đo với timing_idle.json, để biết máy hôm nay có nhanh như hôm đó không
        return [("paper", "seq", ds, n, m) for ds, n in paper_nets() if ds == "fresh3" and "on0" in n for m in Q.MAIN]
    if group == "paper":
        return [("paper", "par5", ds, n, m) for ds, n in paper_nets() for m in Q.MAIN]
    if group in ("fast5", "fast10"):
        return [("fast", mode, ds, n, m) for s, ds, n in nets if (s == "10.000") == (group == "fast10") for m in Q.MAIN for mode in ("seq", "par5")]
    return [("fast", mode, ds, n, "dotccm") for s, ds, n in nets for mode in ("seq", "par5") if s == "1.000" or (s == "5.000" and (mode == "par5" or n == nets[3][2])) or
            (s == "10.000" and ds == "fresh10" and mode == "par5")]


def measure_all(a):
    os.sched_setaffinity(0, {int(x) for x in WATCH.split(",")})
    for group in a.groups or ("calm", "paper", "fast5", "fast10", "dot"):
        todo = [j for j in time_jobs(group) if not jobs.read_ok(path(j[0], j[1], j[2], j[4], j[3]))]
        print("nhóm %s: %d lượt" % (group, len(todo)), flush=True)
        ok = [measure(j) for j in todo]
        print("nhóm %s: %d ok, %d hỏng" % (group, sum(ok), len(ok) - sum(ok)), flush=True)


# ---------------------------------------------------------------- FAR
def far_path(kind, ds, method, net_id):
    return OUT / "far" / kind / ds / method / ("%s.json" % net_id)


def far_jobs():
    five = [("fresh5", d["net_id"]) for d in datasets.list_networks("fresh5")]
    ten = [(ds, n) for s, ds, n in scale_nets() if s == "10.000"]
    return [(k, ds, n, m) for k in Q.KINDS for ds, n in five for m in Q.MAIN] + [(k, ds, n, m) for k in ("null", "pn0.2") for ds, n in ten for m in Q.MAIN]


def run_far(kind, ds, net_id, method):
    S.preload_native_libs()
    t0 = jobs.clock()
    g, _, F = FN.graph_of(kind, ds, net_id)
    cover, err, impl = X.detect(method, g)
    cells = X.pairs(X.score(g, cover, keys=("C", "JOINT")))
    folds = [X.rerun(h, method, mask) for mask, h in X.parts(g)]
    full = [X.rerun(CAL.null_of(g, CAL.CAL_SEEDS[0] + b), method) for b in range(FN_RUNS[ds])]
    rate = lambda t: len({u for u, _ in X.adds(cells, t) if u in F}) / len(F)
    th = {"NR": X.threshold(folds), "FT13": FN.Q05, "FT05": Q.FLOOR}
    if full:
        th["FN"] = X.threshold(full, 0.0, CAL.ALPHA, "count")
    X.save(far_path(kind, ds, method, net_id), {"status": "ok", "kind": kind, "dataset": ds, "net_id": net_id, "method": method, "n": len(g), "K": len(cover), "error": err, "impl": impl,
                                                "gate": X.mixing(g, cover), "thresholds": {k: Q.fin(t) for k, t in th.items()}, "rates": {k: rate(t) for k, t in th.items()},
                                                "folds": [{k: r[k] for k in ("size", "kept", "K", "error", "seconds")} for r in folds], "full_kept": [r["kept"] for r in full],
                                                "seconds": jobs.clock() - t0})
    print("[DONE] far", kind, net_id, method, {k: round(rate(t), 4) for k, t in th.items()}, "%.0f s" % (jobs.clock() - t0), flush=True)


def far(a):
    p = lambda j: far_path(j[1], j[2], j[4], j[3])
    todo = [("far", *j) for j in far_jobs() if not jobs.read_ok(far_path(j[0], j[1], j[3], j[2]))]
    X.stop_if(X.run_jobs("experiments.q1_scale", todo, p, "q1_g6_far", min(a.workers, 2), lambda j: S.LOGS / "q1" / "g6" / ("%s.log" % "_".join(j))))


# ---------------------------------------------------------------- chấm chất lượng ở ba cỡ (từ phủ của lượt đo)
def _score(job):
    from experiments import q2_supplement as Q2
    size, ds, net_id, method = job
    S.preload_native_libs()
    rec = jobs.read_ok(path("fast", "seq", ds, method, net_id)) or jobs.read_ok(path("fast", "par5", ds, method, net_id))
    if not rec:
        return []
    g, truth, _ = FN.graph_of("net", ds, net_id)
    cover = [set(c) for c in rec["cover"]]
    rows = []
    for r, add in (("base", []), ("NR", rec["adds"]), ("FT13", rec["ft13"])):
        gr, wr = P.false_adds(truth, cover, add) if add else (0, 0)
        rows.append({"size": size, "net_id": net_id, "method": method, "rule": r, **Q2.evaluate_cover(ds, g, Q.with_adds(cover, add), truth), "added": len(add), "graded": gr, "false_adds": wr})
    return rows


def score(a):
    js = [(s, ds, n, m) for s, ds, n in scale_nets() for m in Q.MAIN + ("dotccm",)]
    with ProcessPoolExecutor(min(a.workers, 3)) as pool:
        rows = [r for x in pool.map(_score, js) for r in x]
    Q.write_csv(Q.OUT / "scores_g6.csv", rows)
    print("Đã chấm gói 6: %d dòng" % len(rows))


# ---------------------------------------------------------------- báo cáo
def report(a):
    from experiments import idle_timing as HT
    from experiments.q1_dotccm import WHO
    who = dict(WHO, dotccm="DOT-CCM")
    J = {"status": "ok", "paper": {}, "scale": {}, "far": {}, "same": {}}
    med = lambda x: statistics.median(x) if x else None
    R = ["# Gói 6: thời gian, bộ nhớ và FAR khi N lớn hơn 1.000", "", "Sinh bằng `python3 -m experiments.q1_scale report`. Kế hoạch: `PLAN_G6.md`. Máy: AMD Ryzen 5 6600H (6 nhân vật lý), 15 GB RAM cho WSL. "
         "Song song: 5 tiến trình, mỗi tiến trình gắn một nhân vật lý.", ""]
    # máy có chạy như hôm đo cho bài không
    rs = [(jobs.read_ok(path(j[0], j[1], j[2], j[4], j[3])), jobs.read_ok(HT.path_of(j[2], j[4], j[3]))) for j in time_jobs("calm")]
    ra = [x["total"] / y["total_seq_s"] for x, y in rs if x and y]
    R += ["## Máy hôm nay so với hôm đo cho bài", "", "Lượt tuần tự đo lại trên %d cặp (mạng, thuật toán) của fresh3: tỉ số hôm nay / hôm trước, trung vị %.2f, từ %.2f đến %.2f." % (len(ra), med(ra), min(ra), max(ra)), ""] if ra else []
    J["calm"] = {"median": med(ra), "n": len(ra)}
    R += ["## Kiểm tra ước tính song song trong bài", "", "Bài ước tính thời gian 5 nhân bằng phần chậm nhất trong 5 phần đo tuần tự. Dưới đây là thời gian đo thật, cùng mạng, cùng mã chấm của bài. "
          "Trung vị theo mạng, giây; tỉ số là trung vị của (đo thật / ước tính) từng mạng.", ""]
    body = []
    for ds in HT.DEFAULT_SETS:
        for m in Q.MAIN:
            x = [(jobs.read_ok(path("paper", "par5", ds, m, n)), jobs.read_ok(HT.path_of(ds, m, n))) for d, n in paper_nets() if d == ds]
            x = [(p, q) for p, q in x if p and q]
            if not x:
                continue
            v = {"n": len(x), "seq": med([q["total_seq_s"] for _, q in x]), "est": med([q["total_par_s"] for _, q in x]), "real": med([p["total"] for p, _ in x]),
                 "ratio": med([p["total"] / q["total_par_s"] for p, q in x]), "speedup": med([q["total_seq_s"] / p["total"] for p, q in x])}
            J["paper"]["%s|%s" % (ds, m)] = v
            body.append([ds, who[m], v["n"], Q.f(v["seq"], 1), Q.f(v["est"], 1), Q.f(v["real"], 1), Q.f(v["ratio"], 2), Q.f(v["speedup"], 2)])
    R += Q.table(["bộ", "thuật toán", "mạng", "1 nhân", "5 nhân, ước tính của bài", "5 nhân, đo thật", "đo thật / ước tính", "tăng tốc thật"], body) + [""]
    R += ["## Theo cỡ mạng, bộ chấm nhanh", "", "LFR µ = 0,3, 10% đỉnh chồng lấn, 3 mạng mỗi cỡ. Trung vị, giây. Bộ chấm nhanh cho cùng ngưỡng và cùng danh sách thêm với mã của bài (gói 1 và 2). PSS đỉnh tính cả cây tiến trình.", ""]
    body, same, pairs_ = [], 0, 0
    for s, _ in SIZES:
        for m in Q.MAIN + ("dotccm",):
            at = {mode: [r for z, ds, n in scale_nets() if z == s and (r := jobs.read_ok(path("fast", mode, ds, m, n)))] for mode in ("seq", "par5")}
            for r in at["seq"]:
                for q in at["par5"]:
                    if r["net_id"] == q["net_id"]:
                        pairs_ += 1
                        same += r["threshold"] == q["threshold"] and r["adds"] == q["adds"]
            if not at["seq"] and not at["par5"]:
                continue
            v = {k: {"n": len(x), "base": med([r["base"] for r in x]), "score": med([r["score"] for r in x]), "calib": med([r["calib"] for r in x]), "total": med([r["total"] for r in x]),
                     "mem": max([r["peak_pss_mb"] for r in x], default=None)} for k, x in at.items()}
            sp = [r["total"] / q["total"] for r in at["seq"] for q in at["par5"] if r["net_id"] == q["net_id"]]
            v["speedup"] = med(sp)
            J["scale"]["%s|%s" % (s, m)] = v
            gb = lambda x: "-" if x is None else "%.1f" % (x / 1024)
            b = v["seq"] if v["seq"]["n"] else v["par5"]
            body.append([s, who[m], "%d/%d" % (v["seq"]["n"], v["par5"]["n"]), Q.f(b["base"], 1), Q.f(b["score"], 1), Q.f(v["seq"]["total"], 1), Q.f(v["par5"]["total"], 1), Q.f(v["speedup"], 2), gb(v["seq"]["mem"]), gb(v["par5"]["mem"])])
    J["same"] = {"same": same, "pairs": pairs_}
    R += Q.table(["N", "thuật toán", "mạng (1 nhân/5 nhân)", "thuật toán nền", "chấm một lượt", "NR, 1 nhân", "NR, 5 nhân", "tăng tốc", "GB, 1 nhân", "GB, 5 nhân"], body)
    R += ["", "Lượt 1 nhân và 5 nhân cho cùng ngưỡng và cùng danh sách thêm: %d/%d." % (same, pairs_), ""]
    bad = []
    for grp in ("calm", "paper", "fast5", "fast10", "dot"):
        for j in time_jobs(grp):
            p = path(j[0], j[1], j[2], j[4], j[3])
            if p.exists() and not jobs.read_ok(p):
                bad.append(" ".join(j))
    if bad:
        R += ["Lượt không xong (hết bộ nhớ, quá giờ hoặc lỗi): " + "; ".join(bad), ""]
    f = Q.OUT / "scores_g6.csv"
    if f.exists():
        rows = Q.read_csv(f)
        R += ["## Chất lượng ở ba cỡ mạng: ONMI gốc → NR (FT-1.3) / FDP phần thêm của NR", ""]
        body = []
        for m in Q.MAIN + ("dotccm",):
            line = [who[m]]
            for s, _ in SIZES:
                g = lambda r: [x for x in rows if (x["size"], x["method"], x["rule"]) == (s, m, r)]
                gr = sum(int(x["graded"]) for x in g("NR"))
                z = [Q.mean(Q.num(x["onmi"]) for x in g(r)) for r in ("base", "NR", "FT13")]
                J["scale"].setdefault("onmi", {})["%s|%s" % (s, m)] = dict(zip(("base", "NR", "FT13"), z), fdp=sum(int(x["false_adds"]) for x in g("NR")) / gr if gr else None)
                line.append("%s → %s (%s) / %s" % (*[Q.f(x, 3) for x in z], Q.f(sum(int(x["false_adds"]) for x in g("NR")) / gr if gr else None, 2)))
            body.append(line)
        R += Q.table(["thuật toán"] + ["N = " + s for s, _ in SIZES], body) + [""]
    R += ["## FAR trên đỉnh null: trung bình (lớn nhất)", "", "N = 5.000: 6 mạng; N = 10.000: 3 mạng. Cột N = 1.000 là FAR của NR ở E34 (fresh3).", ""]
    body = []
    for kind in Q.KINDS:
        for m in Q.MAIN:
            line = [kind, who[m]]
            old = [r["rates"]["D"]["F_nodes"] for n in FN.extra_nets("fresh3", kind) if (r := jobs.read_ok(FN.path(kind, "fresh3", m, n))) and "rates" in r]
            line.append("%.3f (%.3f)" % (statistics.mean(old), max(old)) if old else "-")
            for size, dss in (("5.000", ("fresh5",)), ("10.000", ("fresh10", "scale10"))):
                rs = [r for j in far_jobs() if j[0] == kind and j[3] == m and j[1] in dss and (r := jobs.read_ok(far_path(kind, j[1], m, j[2])))]
                for r in ("NR", "FT13") + (("FN",) if size == "5.000" else ()):
                    x = [z["rates"][r] for z in rs]
                    if x:
                        J["far"]["%s|%s|%s|%s" % (size, kind, m, r)] = {"mean": statistics.mean(x), "max": max(x), "n": len(x)}
                    line.append("%.3f (%.3f)" % (statistics.mean(x), max(x)) if x else "-")
            body.append(line)
    R += Q.table(["null", "thuật toán", "NR, N = 1.000", "NR, 5.000", "FT-1.3, 5.000", "FN, 5.000", "NR, 10.000", "FT-1.3, 10.000"], body) + [""]
    (Q.OUT / "G6.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    jobs.write_json(Q.OUT / "g6.json", J)
    print("Đã ghi G6.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("far", "time", "score", "report"))
    ap.add_argument("groups", nargs="*")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    {"far": far, "time": measure_all, "score": score, "report": report}[a.cmd](a)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "one":
        {"time": run_time, "far": run_far}[sys.argv[2]](*sys.argv[3:])
    else:
        main()
