# Gói 5 (results/q1/PLAN_G5.md): độ nhạy của NR theo tỉ lệ rút lại, sàn t0, EM, và bản đồ (µt; µw).
#   python3 -m experiments.q1_sens ratio | em       chạy
#   python3 -m experiments.q1_sens score | report   bản đồ (µt; µw) đọc điểm grid4 của q1_gate
from __future__ import annotations

import settings as S

import argparse
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bench import datasets, jobs
from experiments import explore_final as FN, explore_fold as FO, explore_post as P, q1_common as Q, q1_ext as X, q1_fn_nr as G2

OUT = Q.OUT / "raw" / "g5"
SEEDS = (0, 1, 2)
KS = {10: (10,), 3: (3, 2), 2: (2, 2, 1)}   # K: số phần lấy ở từng lần chia, đủ 5 lượt trở lên
RATIOS = ((10, "10%"), (5, "20%"), (3, "33%"), (2, "50%"))
FLOORS = (0.3, 0.5, 0.7, 1.0, 1.3)
EMS = ("E5", "E20", "E200", "STR", "NOBG")
EM_NAME = {"C": "NR (60 bước)", "E5": "5 bước", "E20": "20 bước", "E200": "200 bước", "STR": "khởi tạo theo strength", "NOBG": "không thành phần nền", "BH_ONLY": "bỏ tỉ phần"}


def path(part, kind, method, net_id, seed=0):
    return OUT / part / kind / method / ("%s_p%s.json" % (net_id, seed))


def first():
    return [d["net_id"] for d in datasets.list_networks(Q.DS) if int(d["replicate"]) == 1]


# ---------------------------------------------------------------- chạy
def run_ratio(kind, net_id, method, seed):
    S.preload_native_libs()
    g = FN.graph_of(kind, Q.DS, net_id)[0]
    rec = {"status": "ok", "kind": kind, "net_id": net_id, "method": method, "seed": int(seed), "runs": {}}
    for K, take in KS.items():
        rs = []
        for q, k in enumerate(take):
            for f, (mask, h) in enumerate(X.parts(g, K, [FO.SEED, K, int(seed), q])):
                if f == k:
                    break
                r = X.rerun(h, method, mask)
                rs.append({"size": r["size"], "kept": r["kept"], "tops": sorted(X.tops(r)), "error": r["error"], "seconds": r["seconds"]})
        rec["runs"][str(K)] = rs
    S.check_local_modules()
    X.save(path("ratio", kind, method, net_id, seed), rec)
    print("[DONE] ratio", kind, net_id, method, seed, flush=True)


def run_em(kind, net_id, method, seed="0"):
    S.preload_native_libs()
    g = FN.graph_of(kind, Q.DS, net_id)[0]
    ref = jobs.read_ok(FN.path(kind, Q.DS, method, net_id))
    keys = {"C": "C", "BH_ONLY": "BH_ONLY", **{e: "EM:" + e for e in EMS}}
    base = X.score(g, [set(c) for c in ref["cover"]], keys=tuple(keys.values()))
    runs = {k: [] for k in keys}
    for mask, h in X.parts(g):
        cover, _, _ = X.detect(method, h)
        sc = X.score(h, cover, mask, tuple(keys.values()))
        for k, key in keys.items():
            runs[k].append({"size": int(mask.sum()), "kept": len(sc["keep"]) if sc else 0, "tops": [float(v) for v in sc[key].max(1)[mask] if v >= X.KEEP] if sc else []})
    th = {k: Q.threshold(v, FN.ALPHA, "drop") for k, v in runs.items()}
    old = ref["thresholds"]["D"]
    X.save(path("em", kind, method, net_id), {"status": "ok", "kind": kind, "net_id": net_id, "method": method, "thresholds": {k: Q.fin(t) for k, t in th.items()},
                                              "adds": {k: Q.adds_at(base, t, keys[k]) for k, t in th.items()},
                                              "repro": (old is None and not np.isfinite(th["C"])) or (old is not None and abs(old - th["C"]) < 1e-6)})
    print("[DONE] em", kind, net_id, method, flush=True)


def todo(part):
    if part == "ratio":
        js = [(k, n, m, s) for s in SEEDS for k in ("net", "pn0.2") for n in first() for m in Q.MAIN]
    else:
        js = [("pn0.2", n, m, 0) for n in first() for m in Q.MAIN] + [("net", n, m, 0) for n in Q.nets() for m in Q.MAIN]
    return [(part, *j) for j in js]


def run(part, a):
    p = lambda j: path(j[0], j[1], j[3], j[2], j[4])
    X.stop_if(X.run_jobs("experiments.q1_sens", [j for j in todo(part) if not jobs.read_ok(p(j))], p, "q1_g5_" + part, a.workers,
                         lambda j: S.LOGS / "q1" / "g5" / ("%s.log" % "_".join(j))))


# ---------------------------------------------------------------- chấm
# lượt chạy cho K phần rời nhau ("phủ hết") và cho đúng 5 lượt ("5 lượt"). K = 5: p = 0 của E34, p = 1, 2 của gói 2
def runs_of(rec, ref, g2, K, proto):
    if K == 5:
        p = rec["seed"]
        return G2.e34_runs(ref) if p == 0 else g2["folds"][5 * (p - 1):5 * p]
    rs = rec["runs"][str(K)]
    return rs[:K] if proto == "phủ hết" else rs[:5]


class Scorer:
    def __init__(self, kind, net_id, method):
        self.kind = kind
        self.g, self.truth, self.F = FN.graph_of(kind, Q.DS, net_id)
        self.ref = jobs.read_ok(FN.path(kind, Q.DS, method, net_id))
        self.cover = [set(c) for c in self.ref["cover"]]
        self.memo = {}

    def cells(self, t):
        return [(u, j) for u, j, v in self.ref["cells"]["raw"] if v >= t] if np.isfinite(t) else []

    def __call__(self, adds):
        from experiments import q2_supplement as Q2
        key = tuple(sorted(map(tuple, adds)))
        if key not in self.memo:
            if self.kind == "net":
                gr, wr = P.false_adds(self.truth, self.cover, key) if key else (0, 0)
                self.memo[key] = dict(Q2.evaluate_cover(Q.DS, self.g, Q.with_adds(self.cover, key), self.truth), added=len(key), graded=gr, false_adds=wr)
            else:
                self.memo[key] = {"far": len({u for u, _ in key if u in self.F}) / len(self.F), "added": len(key)}
        return self.memo[key]


def _score_ratio(job):
    kind, net_id, m = job
    S.preload_native_libs()
    sc, rows = Scorer(kind, net_id, m), []
    g2 = jobs.read_ok(G2.path(kind, m, net_id))
    for s in SEEDS:
        rec = jobs.read_ok(path("ratio", kind, m, net_id, s))
        if not rec:
            continue
        for K, r in RATIOS:
            for proto in ("phủ hết", "5 lượt"):
                rs = runs_of(rec, sc.ref, g2, K, proto)
                t = Q.threshold(rs, FN.ALPHA, "drop")
                rows.append({"kind": kind, "net_id": net_id, "method": m, "seed": s, "proto": proto, "ratio": r, "runs": len(rs), "empty": sum(x["kept"] == 0 for x in rs),
                             "threshold": Q.fin(t), **sc(sc.cells(t))})
    return rows


def _score_floor(job):
    kind, net_id, m = job
    S.preload_native_libs()
    sc, rows = Scorer(kind, net_id, m), []
    for f in FLOORS:
        t = Q.threshold(G2.e34_runs(sc.ref), FN.ALPHA, "drop", f)
        rows.append({"kind": kind, "net_id": net_id, "method": m, "floor": f, "threshold": Q.fin(t), "at_floor": t == f, **sc(sc.cells(t))})
    return rows


def _score_em(job):
    kind, net_id, m = job
    S.preload_native_libs()
    rec = jobs.read_ok(path("em", kind, m, net_id))
    if not rec:
        return []
    sc = Scorer(kind, net_id, m)
    return [{"kind": kind, "net_id": net_id, "method": m, "variant": k, "threshold": rec["thresholds"][k], "repro": rec["repro"], **sc(a)} for k, a in rec["adds"].items()]


def score(a):
    js = [(k, n, m) for k in ("net", "pn0.2") for n in first() for m in Q.MAIN]
    with ProcessPoolExecutor(a.workers) as pool:
        for name, fn, j in (("ratio", _score_ratio, js), ("floor", _score_floor, [(k, n, m) for k, n in Q.graphs() for m in Q.MAIN]),
                            ("em", _score_em, [(k, n, m) for k, n in Q.graphs() if k in ("net", "pn0.2") for m in Q.MAIN])):
            rows = [r for x in pool.map(fn, j, chunksize=4) for r in x]
            Q.write_csv(Q.OUT / ("scores_g5_%s.csv" % name), rows)
            print("Đã chấm gói 5, %s: %d dòng" % (name, len(rows)), flush=True)


# ---------------------------------------------------------------- báo cáo
def pooled(rs):
    g = sum(int(r["graded"]) for r in rs)
    return sum(int(r["false_adds"]) for r in rs) / g if g else None


def by_net(rs, c):
    out = {}
    for r in rs:
        out.setdefault(r["net_id"], []).append(Q.num(r[c]))
    return {n: Q.mean(v) for n, v in out.items()}


def report(a):
    from experiments import q1_gate as G7
    from experiments.q1_dotccm import WHO
    J = {"status": "ok", "ratio": {}, "floor": {}, "em": {}, "map": {}, "tests": {}}
    R = ["# Gói 5: độ nhạy của NR", "", "Sinh bằng `python3 -m experiments.q1_sens report`. Kế hoạch: `PLAN_G5.md`. Mọi so sánh ở đây là thăm dò; NR của bài không đổi.", ""]
    rows = Q.read_csv(Q.OUT / "scores_g5_ratio.csv")
    sel = lambda **k: [r for r in rows if all(r[x] == v for x, v in k.items())]
    n_ok = sum(bool(jobs.read_ok(path(j[0], j[1], j[3], j[2], j[4]))) for j in todo("ratio"))
    R += ["## Tỉ lệ đỉnh rút lại mỗi lượt", "", "25 mạng fresh3 (bản lặp 1) và 25 đồ thị null 20%%, 3 lần chia. Việc xong %d/%d. `phủ hết`: K phần rời nhau (10, 5, 3, 2 lượt). "
          "`5 lượt`: luôn 5 lượt chạy lại, để tách ảnh hưởng của tỉ lệ khỏi số lượt." % (n_ok, len(todo("ratio"))), ""]
    for proto in ("phủ hết", "5 lượt"):
        body = []
        for m in Q.MAIN:
            for _, r in RATIOS:
                x, y = sel(kind="net", method=m, proto=proto, ratio=r), sel(kind="pn0.2", method=m, proto=proto, ratio=r)
                sd = [statistics.stdev(v) for v in ([Q.num(q["onmi"]) for q in x if q["net_id"] == n] for n in first()) if len(v) > 1]
                v = {"onmi": Q.mean(by_net(x, "onmi").values()), "fdp": pooled(x), "added": Q.mean(float(q["added"]) for q in x), "far": Q.mean(by_net(y, "far").values()),
                     "far_max": max(by_net(y, "far").values()), "sd": statistics.mean(sd), "empty": sum(int(q["empty"]) for q in x) / sum(int(q["runs"]) for q in x)}
                J["ratio"]["%s|%s|%s" % (proto, m, r)] = v
                body.append([WHO[m], r, Q.f(v["onmi"]), Q.f(v["sd"]), Q.f(v["fdp"], 3), Q.f(v["added"], 1), "%.3f (%.3f)" % (v["far"], v["far_max"]), Q.f(v["empty"], 2)])
        R += ["### " + proto, ""] + Q.table(["thuật toán", "tỉ lệ", "ONMI", "độ lệch giữa 3 lần chia", "FDP", "thêm/mạng", "FAR null 20% (lớn nhất)", "tỉ lệ lượt rỗng"], body) + [""]
        res = Q.family({(WHO[m], r + " − 20%"): Q.pair(by_net(sel(kind="net", method=m, proto=proto, ratio=r), "onmi"), by_net(sel(kind="net", method=m, proto=proto, ratio="20%"), "onmi"))
                        for m in Q.MAIN for _, r in RATIOS if r != "20%"})
        J["tests"]["ratio " + proto] = {"|".join(k): v for k, v in res.items()}
        R += ["ONMI so với 20%, trung bình 3 lần chia theo mạng, BH trên 18 phép:", ""] + Q.test_table(res, ("thuật toán",)) + [""]
    rows = Q.read_csv(Q.OUT / "scores_g5_floor.csv")
    R += ["## Sàn t₀", "", "Tính lại từ điểm đã lưu của E34 (100 mạng, 62 đồ thị null). Sàn của NR là 0,5. Mỗi ô: ONMI / FDP / FAR lớn nhất trong ba loại null / tỉ lệ mạng có ngưỡng bằng sàn.", ""]
    body = []
    for m in Q.MAIN:
        line = [WHO[m]]
        for f in FLOORS:
            x = [r for r in rows if r["method"] == m and float(r["floor"]) == f]
            net = [r for r in x if r["kind"] == "net"]
            v = {"onmi": Q.mean(Q.num(r["onmi"]) for r in net), "fdp": pooled(net), "at": statistics.mean(r["at_floor"] == "True" for r in net),
                 "far": max(Q.mean(float(r["far"]) for r in x if r["kind"] == k) for k in Q.KINDS)}
            J["floor"]["%s|%g" % (m, f)] = v
            line.append("%s / %s / %s / %.2f" % (Q.f(v["onmi"]), Q.f(v["fdp"], 3), Q.f(v["far"], 3), v["at"]))
        body.append(line)
    R += Q.table(["thuật toán"] + ["t₀ = %g" % f for f in FLOORS], body) + [""]
    get = lambda m, f: {r["net_id"]: Q.num(r["onmi"]) for r in rows if r["kind"] == "net" and r["method"] == m and float(r["floor"]) == f}
    res = Q.family({(WHO[m], "t₀ = %g − 0,5" % f): Q.pair(get(m, f), get(m, 0.5)) for m in Q.MAIN for f in FLOORS if f != 0.5})
    J["tests"]["floor"] = {"|".join(k): v for k, v in res.items()}
    R += ["ONMI so với t₀ = 0,5, BH trên 24 phép:", ""] + Q.test_table(res, ("thuật toán",)) + [""]
    rows = Q.read_csv(Q.OUT / "scores_g5_em.csv")
    rep = {(r["kind"], r["net_id"], r["method"]): r["repro"] == "True" for r in rows}
    R += ["## EM và tỉ phần", "", "100 mạng fresh3 và 25 đồ thị null 20%%; mỗi biến thể có ngưỡng hiệu chỉnh riêng từ cùng 5 lượt chạy lại. Biến thể gốc tái tạo ngưỡng E34: %d/%d. "
          "Mỗi ô: ONMI / FDP / FAR null 20%% / thêm mỗi mạng." % (sum(rep.values()), len(rep)), ""]
    body = []
    for m in Q.MAIN:
        line = [WHO[m]]
        for k in EM_NAME:
            x = [r for r in rows if r["method"] == m and r["variant"] == k]
            net = [r for r in x if r["kind"] == "net"]
            v = {"onmi": Q.mean(Q.num(r["onmi"]) for r in net), "fdp": pooled(net), "far": Q.mean(float(r["far"]) for r in x if r["kind"] == "pn0.2"), "added": Q.mean(float(r["added"]) for r in net)}
            J["em"]["%s|%s" % (m, k)] = v
            line.append("%s / %s / %s / %.0f" % (Q.f(v["onmi"]), Q.f(v["fdp"], 3), Q.f(v["far"], 3), v["added"]))
        body.append(line)
    R += Q.table(["thuật toán"] + list(EM_NAME.values()), body) + [""]
    get = lambda m, k: {r["net_id"]: Q.num(r["onmi"]) for r in rows if r["kind"] == "net" and r["method"] == m and r["variant"] == k}
    res = Q.family({(WHO[m], EM_NAME[k] + " − NR"): Q.pair(get(m, k), get(m, "C")) for m in Q.MAIN for k in EM_NAME if k != "C"})
    J["tests"]["em"] = {"|".join(k): v for k, v in res.items()}
    R += ["ONMI so với NR, BH trên 36 phép:", ""] + Q.test_table(res, ("thuật toán",)) + [""]
    T = G7.Table("dev")
    g4 = {d["net_id"] for d in datasets.list_networks("grid4")}
    V = (0.1, 0.2, 0.3, 0.4, 0.5)
    R += ["## Bản đồ (µt; µw), 75 mạng LFR mới (3 mạng mỗi ô, chồng lấn 200×2, 400×2, 400×3)", "",
          "Hàng: µt; cột: µw. Mỗi ô: hiệu ONMI NR − gốc / FDP phần thêm của NR (gộp 3 mạng). Đây cũng là dữ liệu phát triển của gói 7. Ba mạng mỗi ô nên chỉ mô tả.", ""]
    for m in Q.MAIN:
        body = []
        for t in V:
            line = ["%g" % t]
            for w in V:
                on = lambda r: [Q.num(x["onmi"]) for n, x in T.at["net", m, r].items() if n in g4 and T.reg[n] == (t, w)]
                d = Q.mean(p - q for p, q in zip(on("NR"), on("base")))
                z = pooled([x for n, x in T.at["net", m, "NR"].items() if n in g4 and T.reg[n] == (t, w)])
                J["map"]["%s|%g|%g" % (m, t, w)] = {"gain": d, "fdp": z, "base": Q.mean(on("base")), "ft13": Q.mean(on("FT13")), "nr": Q.mean(on("NR"))}
                line.append("%+.3f / %s" % (d, Q.f(z, 2)))
            body.append(line)
        R += ["### " + WHO[m], ""] + Q.table(["µt \\ µw"] + ["%g" % w for w in V], body) + [""]
    (Q.OUT / "G5.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    jobs.write_json(Q.OUT / "g5.json", J)
    print("Đã ghi G5.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("ratio", "em", "score", "report"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    {"ratio": lambda a: run("ratio", a), "em": lambda a: run("em", a), "score": score, "report": report}[a.cmd](a)


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "one":
        {"ratio": run_ratio, "em": run_em}[sys.argv[2]](*sys.argv[3:])
    else:
        main()
