# E24 (PLAN_E24.md): lớp xác nhận so với cách hậu xử lý đơn giản trên fresh2; E25 (PLAN_E25.md): trên mạng thật có nhãn.
#   python3 -m experiments.explore_post run <bộ>     fresh2 | nocd_fb | nocd_mag
#   python3 -m experiments.explore_post score
#   python3 -m experiments.explore_post report       ghi results/explore/E24.md và E25.md
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp

import settings as S
from bench import datasets, jobs, stats
from experiments import explore_audit, explore_calib as CAL, explore_layer as L

OUT = S.RESULTS / "explore" / "post"
MAIN = L.MAIN
# E: ngưỡng 0,5; C: như E22; FRAC_C: tỉ lệ strength của u đi vào C, ngưỡng hiệu chỉnh, sàn 0,5 (điều kiện cộng đồng
# mạnh của Radicchi và cộng sự 2004 cho u); PRAW_C: −log10 p thô, ngưỡng hiệu chỉnh, sàn 0,5 như C (đối chiếu: bỏ BH và
# tỉ phần); LFM: thêm khi độ thích hợp k_in / (k_in + k_out) của C tăng (Lancichinetti và cộng sự 2009, alpha = 1)
RULES = ("E", "C", "FRAC_C", "PRAW_C", "LFM")
# sàn của FRAC_C chọn trên tune1 (lệnh tune), như sàn 0,5 của E đã chọn trên tune1 ở E10
TUNE_SET = "tune1"
FRAC_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
FLOOR_FILE = S.RESULTS / "explore" / "post" / "frac_floor.json"
CALIBRATED = {"C": CAL.T_MIN, "FRAC_C": None, "PRAW_C": CAL.T_MIN}


def floors():
    out = dict(CALIBRATED)
    out["FRAC_C"] = float(jobs.read_ok(FLOOR_FILE)["floor"])
    return out
SETS = ("fresh2", "nocd_fb", "nocd_mag")
NULL_SEED = {"fresh2": CAL.NULL_SEED, "nocd_fb": 25000}
BOOT_SEED = 2024
Q = 0.05


def src_path(ds, method, net_id):
    if ds == "fresh2":
        return CAL.src_path(ds, method, net_id)
    return OUT / "source" / ds / method / ("%s.json" % net_id)


def path(ds, method, rule, net_id):
    return OUT / "raw" / ds / method / rule / ("%s.json" % net_id)


def null_path(ds, method, net_id):
    return OUT / "null" / ds / method / ("%s.json" % net_id)


def null_nets(ds):
    if ds == "fresh2":
        return CAL.null_nets()
    if ds == "nocd_fb":
        return [d["net_id"] for d in datasets.list_networks(ds)]
    return []


# điểm của mọi cặp (u, C), u ∉ C, trên các cộng đồng 2..n/2 đỉnh; -inf ở ô không xét
def all_scores(g, cover):
    from dotccm import competitive, cpoisson
    from dotccm.ccm import CCM
    n = g.number_of_nodes()
    keep = [j for j, c in enumerate(cover) if 2 <= len(c) <= n / 2]
    if not keep:
        return None
    kept = [set(cover[j]) for j in keep]
    model = CCM(g)
    law = cpoisson.make_law(g, model, "gamma")
    P, T = cpoisson.node_core_pvalues(g, kept, model, "cpoisson", law)[:2]
    member, share = competitive.shares(g, model, kept)
    off = lambda x: np.where(member, -np.inf, x)
    s = model.s[:, None]
    out = {"keep": keep, "nodes": [int(u) for u in model.nodes], "n": n}
    out["C"] = off(competitive.scores(competitive.bh_adjusted(P, member), share))
    out["PRAW_C"] = off(-np.log10(np.maximum(P, competitive.P_FLOOR)))
    out["FRAC_C"] = off(np.divide(T, s, out=np.zeros_like(T), where=s > 0))
    M = member.astype(float)
    kin, vol = (T * M).sum(0), (s * M).sum(0)
    gain = ((kin[None, :] + 2 * T) * vol[None, :] > kin[None, :] * (vol[None, :] + s)) & (T > 0)
    out["LFM"] = off(np.where(gain, 1.0, -np.inf))
    return out


def key_of(rule):
    return "C" if rule == "E" else rule


def apply(sc, cover, rule, t):
    fin = [set(c) for c in cover]
    if sc is None or not np.isfinite(t):
        return fin, []
    adds = [(sc["nodes"][i], sc["keep"][j]) for i, j in zip(*np.nonzero(sc[key_of(rule)] >= t))]
    for u, j in adds:
        fin[j].add(u)
    return fin, adds


def pick(tops, floor):
    rate = lambda t: statistics.mean(float((x >= t).mean()) for x in tops)
    cands = sorted({floor} | {float(v) for x in tops for v in x if np.isfinite(v) and v > floor})
    return next((c for c in cands if rate(c) <= CAL.ALPHA), float("inf"))


# như CAL.calibrate, cùng seed và cùng phủ null cho mọi quy tắc có hiệu chỉnh
def calibrate(g, method):
    fl = floors()
    tops = {k: [] for k in fl}
    info = []
    for seed in CAL.CAL_SEEDS:
        h = CAL.null_of(g, seed)
        t0 = jobs.clock()
        rec = {"seed": seed}
        try:
            cover = explore_audit.detect(method, h)
        except Exception as e:
            cover, rec["detector_error"] = [], "%s: %s" % (type(e).__name__, e)
        sc = all_scores(h, cover)
        for k in CALIBRATED:
            ok = sc is not None and sc[k].shape[1]
            tops[k].append(sc[k].max(1) if ok else np.full(h.number_of_nodes(), -np.inf))
        rec.update({"K": len(cover), "kept": len(sc["keep"]) if sc else 0, "seconds": jobs.clock() - t0})
        info.append(rec)
    return {k: pick(tops[k], f) for k, f in fl.items()}, info


def thresholds(th, rule):
    return CAL.T_MIN if rule == "E" else 0.5 if rule == "LFM" else th[rule]


# mức thuộc thêm (u, C) chỉ chấm được khi u có nhãn; sai khi u không thuộc cộng đồng thật giao nhiều nhất với C
def false_adds(truth, cover, adds):
    lab = set().union(*truth) if truth else set()
    best = [max(range(len(truth)), key=lambda i: len(truth[i] & c)) if c else -1 for c in cover]
    graded = [(u, c) for u, c in adds if u in lab]
    return len(graded), sum(1 for u, c in graded if best[c] < 0 or u not in truth[best[c]])


def run_net(ds, net_id, method):
    S.preload_native_libs()
    import dotccm
    g0, truth = datasets.load(ds, net_id)
    g = dotccm.canonical_graph(g0)
    tr = [set(c) for c in truth]
    src = jobs.read_ok(src_path(ds, method, net_id))
    if src is None:
        t0 = jobs.clock()
        cover = explore_audit.detect(method, g)
        jobs.write_json(src_path(ds, method, net_id), {"status": "ok", "dataset": ds, "net_id": net_id, "method": method,
                                                       "cover": [sorted(c) for c in cover], "seconds": jobs.clock() - t0})
    else:
        cover = [set(c) for c in src["cover"]]
    t0 = jobs.clock()
    sc = all_scores(g, cover)
    t_layer = jobs.clock() - t0
    t0 = jobs.clock()
    th, info = calibrate(g, method)
    t_cal = jobs.clock() - t0
    for rule in RULES:
        t = thresholds(th, rule)
        fin, adds = apply(sc, cover, rule, t)
        graded, wrong = false_adds(tr, cover, adds)
        jobs.write_json(path(ds, method, rule, net_id), {
            "status": "ok", "dataset": ds, "net_id": net_id, "method": method, "rule": rule,
            "cover": [sorted(c) for c in fin], "added": len(adds), "nodes": len({u for u, _ in adds}),
            "added_labelled": graded, "false_adds": wrong, "K": len(cover), "kept": len(sc["keep"]) if sc else 0,
            "threshold": t if np.isfinite(t) else None,
            "layer_seconds": t_layer + (t_cal if rule in CALIBRATED else 0.0),
            "calibration": info if rule == "C" else None, "floors": floors()})
    S.check_local_modules()
    print("[DONE] %s %s %s K %d %s" % (ds, net_id, method, len(cover), " ".join("%s %.3f" % kv for kv in th.items())))


def run_null(ds, net_id, method):
    S.preload_native_libs()
    import dotccm
    g = dotccm.canonical_graph(datasets.load(ds, net_id)[0])
    h = CAL.null_of(g, NULL_SEED[ds])
    n = h.number_of_nodes()
    rec = {"status": "ok", "dataset": ds, "net_id": net_id, "method": method, "seed": NULL_SEED[ds], "n_nodes": n}
    try:
        cover = explore_audit.detect(method, h)
    except Exception as e:
        cover, rec["detector_error"] = [], "%s: %s" % (type(e).__name__, e)
    sc = all_scores(h, cover)
    th, info = calibrate(h, method)
    rec.update({"K": len(cover), "kept": len(sc["keep"]) if sc else 0, "calibration": info, "rules": {}, "floors": floors(),
                "thresholds": {k: (v if np.isfinite(v) else None) for k, v in th.items()}})
    for rule in RULES:
        _, adds = apply(sc, cover, rule, thresholds(th, rule))
        rec["rules"][rule] = {"added": len(adds), "nodes": len({u for u, _ in adds}) / n}
    S.check_local_modules()
    jobs.write_json(null_path(ds, method, net_id), rec)
    print("[DONE] null %s %s %s %s" % (ds, net_id, method, " ".join("%s %.4f" % (r, rec["rules"][r]["nodes"])
                                                                   for r in RULES)))


def tune_path(method, net_id):
    return OUT / "tune" / method / ("%s.json" % net_id)


# ONMI-MGH của FRAC với ngưỡng cố định bằng từng giá trị lưới, trên phủ của thuật toán (không hiệu chỉnh)
def run_tune(ds, net_id, method):
    S.preload_native_libs()
    import dotccm
    from bench import metrics
    from dotccm import cpoisson
    from dotccm.ccm import CCM
    g0, truth = datasets.load(ds, net_id)
    g = dotccm.canonical_graph(g0)
    t0 = jobs.clock()
    cover = explore_audit.detect(method, g)
    jobs.write_json(src_path(ds, method, net_id), {"status": "ok", "dataset": ds, "net_id": net_id, "method": method,
                                                   "cover": [sorted(c) for c in cover], "seconds": jobs.clock() - t0})
    n = g.number_of_nodes()
    keep = [j for j, c in enumerate(cover) if 2 <= len(c) <= n / 2]
    rec = {"status": "ok", "dataset": ds, "net_id": net_id, "method": method,
           "base": metrics.evaluate(ds, g, cover, truth)["onmi_mgh"], "grid": {}}
    if keep:
        model = CCM(g)
        T, _, member = cpoisson.pair_stats(g, [set(cover[j]) for j in keep], model)
        s = model.s[:, None]
        frac = np.where(member, -np.inf, np.divide(T, s, out=np.zeros_like(T), where=s > 0))
        for t in FRAC_GRID:
            fin, adds = apply({"FRAC_C": frac, "keep": keep, "nodes": [int(u) for u in model.nodes]}, cover, "FRAC_C", t)
            rec["grid"]["%.2f" % t] = {"onmi_mgh": metrics.evaluate(ds, g, fin, truth)["onmi_mgh"], "added": len(adds)}
    S.check_local_modules()
    jobs.write_json(tune_path(method, net_id), rec)
    print("[DONE] tune %s %s" % (net_id, method))


def tune(a):
    todo = [("tune", TUNE_SET, d["net_id"], m) for d in datasets.list_networks(TUNE_SET) for m in MAIN
            if not jobs.read_ok(tune_path(m, d["net_id"]))]
    if todo:
        jobs.run("experiments.explore_post", todo, workers=a.workers, name="explore_post_tune", time_limit=a.time_limit,
                 log_of=lambda j: S.LOGS / "explore" / "post" / ("tune_%s_%s.log" % (j[2], j[3])))
    recs = [jobs.read_ok(tune_path(m, d["net_id"])) for d in datasets.list_networks(TUNE_SET) for m in MAIN]
    ok = [r for r in recs if r]
    if len(ok) != len(recs):
        print("Thiếu %d việc tune; chưa chọn sàn" % (len(recs) - len(ok)))
        return
    # phủ không có cộng đồng nào được xét: FRAC không thêm gì, ONMI bằng phủ gốc ở mọi ngưỡng
    val = lambda r, t: r["grid"]["%.2f" % t]["onmi_mgh"] if r["grid"] else r["base"]
    table = {"%.2f" % t: statistics.mean(val(r, t) for r in ok) for t in FRAC_GRID}
    per = {m: {"%.2f" % t: statistics.mean(val(r, t) for r in ok if r["method"] == m) for t in FRAC_GRID} for m in MAIN}
    best = max(FRAC_GRID, key=lambda t: (round(table["%.2f" % t], 10), t))
    jobs.write_json(FLOOR_FILE, {"status": "ok", "floor": best, "set": TUNE_SET, "grid": list(FRAC_GRID),
                                 "mean_onmi_mgh": table, "per_method": per,
                                 "base": {m: statistics.mean(r["base"] for r in ok if r["method"] == m) for m in MAIN}})
    print("Sàn FRAC_C = %.2f (ONMI trung bình %.4f)" % (best, table["%.2f" % best]))


# một kết quả chỉ tính là xong khi được tính với đúng các sàn hiện hành
def done(p):
    r = jobs.read_ok(p)
    return bool(r) and r.get("floors") == floors()


def run(a):
    ds = a.set
    todo = [("net", ds, d["net_id"], m) for d in datasets.list_networks(ds) for m in MAIN
            if not all(done(path(ds, m, r, d["net_id"])) for r in RULES)]
    if not a.no_null:
        todo += [("null", ds, n, m) for n in null_nets(ds) for m in MAIN if not done(null_path(ds, m, n))]
    todo.sort(key=lambda j: (j[0] != "null", j[3] != "oslom"))

    def failed(job, rc, seconds):
        kind, d, n, m = job
        jobs.failure(path(d, m, "C", n) if kind == "net" else null_path(d, m, n), rc, seconds, a.time_limit,
                     dataset=d, net_id=n, method=m)

    return jobs.run("experiments.explore_post", todo, workers=a.workers, name="explore_post_%s" % ds,
                    time_limit=a.time_limit, on_fail=failed, large_workers=a.large_workers,
                    heavy=lambda j: j[1] == "nocd_mag",
                    log_of=lambda j: S.LOGS / "explore" / "post" / ("%s_%s_%s_%s.log" % (j[0], j[1], j[2], j[3])))


def score_jobs():
    out = []
    for ds in SETS:
        for d in datasets.list_networks(ds):
            n = d["net_id"]
            for m in MAIN:
                if jobs.read_ok(src_path(ds, m, n)):
                    out.append((ds, m, "base", n, str(src_path(ds, m, n))))
                    out += [(ds, m, r, n, str(path(ds, m, r, n))) for r in RULES if path(ds, m, r, n).exists()]
    return out


# Omega như metrics._omega, đếm cặp theo khối hàng: cộng đồng hàng nghìn đỉnh của MAG làm dict các cặp tràn bộ nhớ
def omega_blocks(graph, pred, true, block=256):
    nodes = set(graph.nodes()) | {u for c in pred.communities for u in c} | {u for c in true.communities for u in c}
    index = {u: i for i, u in enumerate(nodes)}
    N = len(index)
    if N < 2:
        return 1.0

    def incidence(communities):
        rows = [index[u] for c in communities for u in c]
        cols = [j for j, c in enumerate(communities) for _ in c]
        return sp.csr_matrix((np.ones(len(rows), dtype=np.int64), (rows, cols)), shape=(N, len(communities)))
    A, B = incidence(pred.communities), incidence(true.communities)
    At, Bt = A.T.tocsr(), B.T.tocsr()
    size = max(A.shape[1], B.shape[1]) + 1
    h1, h2, agree = (np.zeros(size, dtype=np.int64) for _ in range(3))
    for lo in range(0, N, block):
        hi = min(lo + block, N)
        upper = np.arange(N)[None, :] > np.arange(lo, hi)[:, None]
        x, y = (A[lo:hi] @ At).toarray()[upper], (B[lo:hi] @ Bt).toarray()[upper]
        h1 += np.bincount(x, minlength=size)
        h2 += np.bincount(y, minlength=size)
        agree += np.bincount(x[x == y], minlength=size)
    pairs = N * (N - 1) // 2
    obs = int(agree.sum()) / pairs
    exp = sum(int(a) * int(b) for a, b in zip(h1, h2)) / (pairs * pairs)
    return 1.0 if exp == 1 else (obs - exp) / (1 - exp)


def score_mag(job):
    from bench import metrics
    metrics._omega = omega_blocks
    return L.score_one(job)


def score_all(fn, js, workers):
    # tiến trình con bị giết thì dừng với lỗi, không chờ vô hạn
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fn, js, chunksize=2))


def score(workers):
    js = score_jobs()
    print("Chấm %d phủ, %d tiến trình" % (len(js), workers), flush=True)
    rows = score_all(L.score_one, [j for j in js if j[0] != "nocd_mag"], workers)
    print("Xong %d phủ fresh2 và Facebook" % len(rows), flush=True)
    rows += score_all(score_mag, [j for j in js if j[0] == "nocd_mag"], 2)
    for r in rows:
        if r["status"] == "ok" and r["rule"] != "base":
            rec = jobs.read_ok(path(r["dataset"], r["method"], r["rule"], r["net_id"]))
            for k in ("layer_seconds", "threshold", "added_labelled", "nodes"):
                r[k] = rec.get(k)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    rows.sort(key=lambda r: (r["dataset"], r["method"], r["rule"], r["net_id"]))
    with (OUT / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("Đã ghi %s (%d dòng, %d không ok)" % (OUT / "scores.csv", len(rows), sum(r["status"] != "ok" for r in rows)))


def _load():
    with (OUT / "scores.csv").open(encoding="utf-8") as fh:
        return {(r["dataset"], r["method"], r["rule"], r["net_id"]): r for r in csv.DictReader(fh) if r["status"] == "ok"}


def metric_of(ds):
    return "labeled_onmi_mgh" if ds in datasets.REAL else "onmi_mgh"


# so hai quy tắc a − b theo mạng (mạng nào thiếu một trong hai thì bỏ)
def pair(tab, ds, m, a, b):
    k = metric_of(ds)
    vals = {}
    for d in datasets.list_networks(ds):
        n = d["net_id"]
        x, y = tab.get((ds, m, a, n)), tab.get((ds, m, b, n))
        if x and y and L._num(x[k]) is not None and L._num(y[k]) is not None:
            vals[n] = [(L._num(x[k]), L._num(y[k]))]
    if not vals:
        return None
    res = stats.paired(vals)
    res["ci"] = L.boot_ci([a_ - b_ for v in vals.values() for a_, b_ in v])
    res["a"] = statistics.mean(v[0][0] for v in vals.values())
    res["b"] = statistics.mean(v[0][1] for v in vals.values())
    return res


def classify(results):
    ok = [key for key, v in results.items() if v]
    for key, p in zip(ok, L.bh([results[key]["p"] for key in ok])):
        v = results[key]
        v["p_bh"] = p
        v["class"] = "hơn" if v["diff"] > 0 and p <= Q else "kém" if v["diff"] < 0 and p <= Q else "không khác"
    return results


def mean_of(tab, ds, m, rule, k):
    xs = [L._num(r[k]) for key, r in tab.items() if key[0] == ds and key[1] == m and key[2] == rule]
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def fdp(tab, ds, m, rule):
    rows = [r for key, r in tab.items() if key[0] == ds and key[1] == m and key[2] == rule]
    g = sum(int(float(r.get("added_labelled") or 0)) for r in rows)
    return (sum(int(float(r["false_adds"] or 0)) for r in rows) / g) if g else float("nan"), \
        statistics.mean(int(float(r["added"])) for r in rows) if rows else float("nan")


def null_rates(ds, m, rule):
    recs = [jobs.read_ok(null_path(ds, m, n)) for n in null_nets(ds)]
    ok = [r for r in recs if r]
    return (statistics.mean(r["rules"][rule]["nodes"] for r in ok) if ok else float("nan"),
            max((r["rules"][rule]["nodes"] for r in ok), default=float("nan")), len(ok), len(recs))


def f(x, nd=4):
    return "-" if x is None or x != x else "%.*f" % (nd, x)


def mean_table(tab, ds):
    k = metric_of(ds)
    rows = []
    for m in MAIN:
        nets = len({key[3] for key in tab if key[0] == ds and key[1] == m and key[2] == "base"})
        rows.append([m, nets] + [f(mean_of(tab, ds, m, r, k)) for r in ("base",) + RULES])
    return L._table(["Thuật toán", "mạng"] + ["gốc"] + list(RULES), rows)


def side_table(tab, ds, with_null):
    rows = []
    for m in MAIN:
        row = [m]
        for r in RULES:
            p, a = fdp(tab, ds, m, r)
            cell = "%s / %.1f" % (f(p, 3), a)
            if with_null:
                nr, mx, k, tot = null_rates(ds, m, r)
                cell += " / %s (%s)" % (f(nr, 3), f(mx, 3))
            row.append(cell)
        rows.append(row)
    head = "FDP thêm / thêm mỗi mạng" + (" / null trung bình (lớn nhất)" if with_null else "")
    return ["Ô: %s." % head, ""] + L._table(["Thuật toán"] + list(RULES), rows)


def test_table(res, keys):
    rows = []
    for key in keys:
        v = res[key]
        if not v:
            rows.append(list(key) + ["-"] * 7)
            continue
        rows.append(list(key) + ["%+.4f" % v["diff"], "[%+.4f; %+.4f]" % v["ci"], "%d/%d" % (v["win"], v["lose"]),
                                 stats.fp(v["p"]), stats.fp(v.get("p_bh")), v.get("class", "-"), v["n"]])
    return L._table(["Thuật toán", "so sánh", "hiệu", "CI 95%", "hơn/kém", "p", "p_BH", "kết luận", "mạng"], rows)


def repro(tab):
    same = tot = 0
    for d in datasets.list_networks("fresh2"):
        for m in MAIN:
            a, b = jobs.read_ok(path("fresh2", m, "C", d["net_id"])), jobs.read_ok(CAL.path("fresh2", m, "C", d["net_id"]))
            if a and b:
                tot += 1
                same += a["cover"] == b["cover"] and (a["threshold"] == b["threshold"])
    return same, tot


def report_e24(tab):
    ds = "fresh2"
    R = ["# E24: lớp xác nhận so với cách hậu xử lý đơn giản (fresh2, 100 mạng)", "",
         "Sinh bằng `python3 -m experiments.explore_post report`. Kế hoạch: `PLAN_E24.md`. ONMI-MGH, quy ước drop. "
         "Cùng phủ của thuật toán, cùng cộng đồng được xét (2..n/2 đỉnh), chỉ thêm; khác nhau ở điểm và ngưỡng.", ""]
    s, t = repro(tab)
    R += ["Tái tạo E22: phủ và ngưỡng `C` trùng E22 ở %d/%d cặp (mạng, thuật toán)." % (s, t), ""]
    fl = jobs.read_ok(FLOOR_FILE)
    R += ["Sàn của FRAC_C chọn trên %s (ONMI-MGH trung bình trên 6 thuật toán, FRAC ngưỡng cố định): **%.2f**." % (
        fl["set"], fl["floor"]), ""]
    R += L._table(["Sàn"] + list(fl["mean_onmi_mgh"]), [["trung bình"] + [f(v) for v in fl["mean_onmi_mgh"].values()]] +
                  [[m] + [f(v) for v in fl["per_method"][m].values()] for m in MAIN]) + [""]
    R += ["## ONMI-MGH trung bình", ""] + mean_table(tab, ds) + [""]
    R += ["## Thêm và null", ""] + side_table(tab, ds, True) + [""]
    res = classify({(m, "C − %s" % b): pair(tab, ds, m, "C", b) for m in MAIN for b in ("FRAC_C", "LFM")})
    R += ["## Kiểm định chính (Wilcoxon hai phía, BH trên 12 so sánh, q = 0,05)", ""]
    R += test_table(res, [(m, "C − %s" % b) for b in ("FRAC_C", "LFM") for m in MAIN]) + [""]
    abl = {(m, "C − PRAW_C"): pair(tab, ds, m, "C", "PRAW_C") for m in MAIN}
    R += ["## Đối chiếu (mô tả, p không hiệu chỉnh)", ""] + test_table(abl, list(abl)) + [""]
    R += ["## Quyết định theo kế hoạch", ""]
    for b in ("FRAC_C", "LFM"):
        cls = [res[(m, "C − %s" % b)]["class"] if res[(m, "C − %s" % b)] else "thiếu" for m in MAIN]
        up, down = cls.count("hơn"), cls.count("kém")
        nr = [null_rates(ds, m, b)[0] for m in MAIN]
        verdict = "C hơn %s" % b if up >= 3 and down == 0 else "C không hơn %s" % b
        R.append("- %s: C hơn ở %d/6, kém ở %d/6; null của %s lớn nhất %s → **%s**" % (
            b, up, down, b, f(max(nr), 3), verdict))
    return R


def report_e25(tab):
    R = ["# E25: lớp xác nhận trên mạng thật có nhãn chồng lấn (Shchur & Günnemann 2019)", "",
         "Sinh bằng `python3 -m experiments.explore_post report`. Kế hoạch: `PLAN_E25.md`. ONMI-MGH trên đồ thị con các "
         "đỉnh có nhãn (phủ chiếu lên các đỉnh này). FDP chỉ tính trên mức thuộc thêm của đỉnh có nhãn.", ""]
    ds = "nocd_fb"
    R += ["## Facebook ego (10 mạng)", ""] + mean_table(tab, ds) + [""] + side_table(tab, ds, True) + [""]
    lab = []
    for m in MAIN:
        rows = [r for key, r in tab.items() if key[0] == ds and key[1] == m and key[2] == "C"]
        a = sum(int(float(r["added"])) for r in rows)
        g = sum(int(float(r.get("added_labelled") or 0)) for r in rows)
        lab.append("%s %s" % (m, f(g / a, 2) if a else "-"))
    R += ["Tỉ lệ mức thuộc thêm của `C` rơi vào đỉnh có nhãn: " + ", ".join(lab) + ".", ""]
    prim = classify({(m, "C − gốc"): pair(tab, ds, m, "C", "base") for m in MAIN})
    R += ["### Kiểm định chính: C so với phủ gốc (BH trên 6)", ""] + test_table(prim, list(prim)) + [""]
    sec = classify({(m, "C − %s" % b): pair(tab, ds, m, "C", b) for m in MAIN for b in ("FRAC_C", "LFM")})
    R += ["### Phụ: C so với cách đơn giản (BH trên 12)", ""]
    R += test_table(sec, [(m, "C − %s" % b) for b in ("FRAC_C", "LFM") for m in MAIN]) + [""]
    eg = {(m, "E − gốc"): pair(tab, ds, m, "E", "base") for m in MAIN}
    R += ["### Mô tả: E so với phủ gốc (p không hiệu chỉnh)", ""] + test_table(eg, list(eg)) + [""]
    up = sum(1 for v in prim.values() if v and v["class"] == "hơn")
    down = sum(1 for v in prim.values() if v and v["class"] == "kém")
    miss = sum(1 for v in prim.values() if not v)
    bad = [m for m in MAIN if not null_rates(ds, m, "C")[0] <= L.NULL_MAX]
    verdict = ("Có ích trên mạng thật" if up >= 3 and down == 0 else
               "Không gây hại nhưng ít tác dụng" if down == 0 else "Gây hại với một số thuật toán")
    R += ["### Quyết định theo kế hoạch", "",
          "- C − gốc: hơn %d/6, kém %d/6, thiếu %d → **%s**" % (up, down, miss, verdict),
          "- null của C (10 đồ thị, seed %d) không đạt ≤ 0,05: %s" % (NULL_SEED[ds], ", ".join(bad) or "không"), ""]
    ds = "nocd_mag"
    R += ["## MAG (2 mạng, mô tả)", ""]
    k = metric_of(ds)
    rows = []
    for d in datasets.list_networks(ds):
        n = d["net_id"]
        for m in MAIN:
            cells = []
            for r in ("base",) + RULES:
                x = tab.get((ds, m, r, n))
                cells.append(f(L._num(x[k])) if x else "-")
            p, a = fdp({key: v for key, v in tab.items() if key[3] == n}, ds, m, "C")
            th = tab.get((ds, m, "C", n), {}).get("threshold")
            rows.append([n, m] + cells + [f(p, 3), "%.0f" % a if a == a else "-", th or "∞"])
    R += L._table(["Mạng", "Thuật toán", "gốc"] + list(RULES) + ["FDP C", "thêm C", "t* C"], rows) + [""]
    return R


def report():
    L.BOOT_SEED = BOOT_SEED
    tab = _load()
    (S.RESULTS / "explore" / "E24.md").write_text("\n".join(report_e24(tab)), encoding="utf-8")
    (S.RESULTS / "explore" / "E25.md").write_text("\n".join(report_e25(tab)), encoding="utf-8")
    print("Đã ghi %s và E25.md" % (S.RESULTS / "explore" / "E24.md"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("tune", "run", "score", "report"))
    ap.add_argument("set", nargs="?", choices=SETS)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--large-workers", type=int, default=1)
    ap.add_argument("--time-limit", type=int, default=21600)
    ap.add_argument("--no-null", action="store_true")
    a = ap.parse_args(argv)
    {"tune": lambda: tune(a), "run": lambda: run(a), "score": lambda: score(a.workers), "report": report}[a.cmd]()


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "one":
        {"null": run_null, "net": run_net, "tune": run_tune}[sys.argv[2]](*sys.argv[3:6])
    else:
        main()
