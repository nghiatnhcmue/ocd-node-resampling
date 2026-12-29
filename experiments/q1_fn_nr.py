# Gói 2 (results/q1/PLAN_G2.md): FN (null CCM toàn phần) và NR (đỉnh rút lại) với cùng α, B, sàn, cách xử lý lượt rỗng; biên Pareto.
#   python3 -m experiments.q1_fn_nr run | score | report
from __future__ import annotations

import settings as S

import argparse
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bench import jobs
from experiments import explore_calib as CAL, explore_final as FN, explore_post as P, q1_common as Q

OUT = Q.OUT / "raw" / "g2"
SCORES = Q.OUT / "scores_g2.csv"
RATES = Q.OUT / "rates_g2.csv"
NULLS = 20
PARTS = 4
ALPHAS = (0.01, 0.02, 0.03, 0.05)
BS = (5, 10, 20)
POLICIES = ("drop", "count")
PRIMARY = (0.02, 5)
BOOT = 2000
BOOT_SEED = 2060


def path(kind, method, net_id):
    return OUT / kind / method / ("%s.json" % net_id)


def run_one(kind, net_id, method):
    S.preload_native_libs()
    g = FN.graph_of(kind, Q.DS, net_id)[0]
    full, folds = [], []
    for b in range(NULLS):
        t0 = jobs.clock()
        h = CAL.null_of(g, CAL.CAL_SEEDS[0] + b)
        t1 = jobs.clock()
        cover, err = FN.detect(method, h)
        t2 = jobs.clock()
        sc = Q.fast_scores(h, cover)
        full.append({"size": len(h), "kept": len(sc["keep"]) if sc else 0, "tops": Q.tops_of(sc), "error": err,
                     "seconds": [t1 - t0, t2 - t1, jobs.clock() - t2]})
    for p in range(1, PARTS):
        t0 = jobs.clock()
        for mask, h in Q.fold_graphs(g, p):
            t1 = jobs.clock()
            cover, err = FN.detect(method, h)
            t2 = jobs.clock()
            sc = Q.fast_scores(h, cover, rows=mask)
            folds.append({"size": int(mask.sum()), "kept": len(sc["keep"]) if sc else 0, "tops": Q.tops_of(sc, mask), "error": err,
                          "seconds": [t1 - t0, t2 - t1, jobs.clock() - t2]})
            t0 = jobs.clock()
    S.check_local_modules()
    jobs.write_json(path(kind, method, net_id), {"status": "ok", "kind": kind, "net_id": net_id, "method": method, "full": full, "folds": folds})
    print("[DONE]", kind, net_id, method, flush=True)


def run(a):
    todo = [(k, n, m) for k, n in Q.graphs() for m in Q.MAIN if not jobs.read_ok(path(k, m, n))]
    # các đồ thị null và bản lặp nhỏ trước, để kết quả từng phần vẫn cân đối theo chế độ
    todo.sort(key=lambda j: (j[0] == "net", j[1].rsplit("seed", 1)[-1]))
    jobs.run("experiments.q1_fn_nr", todo, workers=a.workers, name="q1_g2", time_limit=Q.TIME_LIMIT,
             on_fail=lambda j, rc, s: jobs.failure(path(j[0], j[2], j[1]), rc, s, Q.TIME_LIMIT, kind=j[0], net_id=j[1], method=j[2]),
             log_of=lambda j: S.LOGS / "q1" / "g2" / ("%s.log" % "_".join(j)))


# 5 phần của E34 (lần chia đầu) theo dạng của tệp này
def e34_runs(ref):
    tops = {}
    for f, v in ref["tops"]["raw"]["C"]:
        tops.setdefault(f, []).append(v)
    return [{"size": s, "kept": ref["kept_folds"]["raw"][f], "tops": tops.get(f, [])} for f, s in enumerate(ref["fold_sizes"])]


def runs_of(rec, ref):
    return {"FN": rec["full"], "NR": e34_runs(ref) + rec["folds"]}


def rules():
    return [(m, a, b, p) for m in ("FN", "NR") for a in ALPHAS for b in BS for p in POLICIES]


def thresholds(rec, ref):
    r = runs_of(rec, ref)
    return {(m, a, b, p): Q.threshold(r[m][:b], a, p) for m, a, b, p in rules()}


# giây cho mỗi lượt chạy lại, đo trong cùng việc: sinh đồ thị + thuật toán + chấm
def per_run(rec):
    return {"FN": statistics.mean(sum(x["seconds"]) for x in rec["full"]), "NR": statistics.mean(sum(x["seconds"]) for x in rec["folds"])}


def _score(job):
    from experiments import q2_supplement as Q2
    kind, net_id, m = job
    S.preload_native_libs()
    rec, ref = jobs.read_ok(path(kind, m, net_id)), jobs.read_ok(FN.path(kind, Q.DS, m, net_id))
    if not rec or not ref:
        return []
    th = thresholds(rec, ref)
    th[("FT", 0.0, 0, "-")] = FN.Q05
    cells = [(u, j, v) for u, j, v in ref["cells"]["raw"]]
    # kiểm tra tái tạo: FN của E22 (B = 2, α = 0,025, count) và NR của E34 (B = 5, α = 0,02, drop)
    r = runs_of(rec, ref)
    rep = {"C": Q.threshold(r["FN"][:2], CAL.ALPHA, "count"), "D": Q.threshold(r["NR"][:5], FN.ALPHA, "drop")}
    ok = {k: (ref["thresholds"][k] is None and not np.isfinite(t)) or (ref["thresholds"][k] is not None and abs(ref["thresholds"][k] - t) < 1e-6)
          for k, t in rep.items()}
    sec = per_run(rec)
    g, truth, F = FN.graph_of(kind, Q.DS, net_id)
    cover = [set(c) for c in ref["cover"]]
    memo, rows = {}, []
    for (rule, al, b, pol), t in th.items():
        row = {"kind": kind, "net_id": net_id, "method": m, "rule": rule, "alpha": al, "B": b, "policy": pol, "threshold": Q.fin(t),
               "calib_seconds": b * sec.get(rule, 0.0), "repro_C": ok["C"], "repro_D": ok["D"]}
        adds = [(u, j) for u, j, v in cells if v >= t]
        z = len(adds)  # các tập thêm lồng nhau theo ngưỡng nên số ô xác định tập
        if z not in memo:
            if kind == "net":
                graded, wrong = P.false_adds(truth, cover, adds) if adds else (0, 0)
                memo[z] = dict(Q2.evaluate_cover(Q.DS, g, Q.with_adds(cover, adds), truth), added=len(adds), graded=graded, false_adds=wrong)
            else:
                memo[z] = {"far": len({u for u, _ in adds if u in F}) / len(F)}
        rows.append(dict(row, **memo[z]))
    return rows


def score(a):
    js = [(k, n, m) for k, n in Q.graphs() for m in Q.MAIN]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for x in pool.map(_score, js, chunksize=4) for r in x]
    Q.write_csv(SCORES, [r for r in rows if r["kind"] == "net"])
    Q.write_csv(RATES, [r for r in rows if r["kind"] != "net"])
    n = {(r["kind"], r["net_id"], r["method"]): (r["repro_C"], r["repro_D"]) for r in rows}
    print("Đã chấm gói 2: %d dòng; tái tạo FN %d/%d, NR %d/%d" % (len(rows), sum(x for x, _ in n.values()), len(n), sum(y for _, y in n.values()), len(n)))


# ---------------------------------------------------------------- báo cáo
def key(r):
    return r["rule"], float(r["alpha"]), int(r["B"]), r["policy"]


FT = ("FT", 0.0, 0, "-")


def name(k):
    return "FT-1.3" if k == FT else "%s α=%g B=%d" % k[:3]


# điểm không bị trội: ONMI lớn hơn, FAR, FDP, giây nhỏ hơn thì tốt
def pareto(pts):
    v = {k: (-x["onmi"], x["far"], x["fdp"], x["sec"]) for k, x in pts.items()}
    dom = lambda a, b: all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))
    return {k for k in v if not any(dom(v[o], v[k]) for o in v if o != k)}


class Table:
    def __init__(self):
        self.net, self.far = {}, {}
        for r in Q.read_csv(SCORES):
            self.net.setdefault((r["method"],) + key(r), {})[r["net_id"]] = r
        for r in Q.read_csv(RATES):
            self.far.setdefault((r["method"],) + key(r), {}).setdefault(r["kind"], {})[r["net_id"]] = float(r["far"])

    def col(self, m, k, c):
        return {n: Q.num(r[c]) for n, r in self.net.get((m,) + k, {}).items()}

    def fdp(self, m, k, nets=None):
        rs = [r for n, r in self.net[(m,) + k].items() if nets is None or n in nets]
        g = sum(int(r["graded"]) for r in rs)
        return sum(int(r["false_adds"]) for r in rs) / g if g else 0.0

    def rate(self, m, k, kind):
        return self.far[(m,) + k].get(kind, {})

    # một điểm của biên: ONMI, FAR lớn nhất trong ba loại null (trung bình theo đồ thị), FDP gộp, giây hiệu chỉnh
    def point(self, m, k):
        return {"onmi": Q.mean(self.col(m, k, "onmi").values()), "far": max(statistics.mean(v.values()) for v in self.far[(m,) + k].values()),
                "fdp": self.fdp(m, k), "sec": Q.mean(self.col(m, k, "calib_seconds").values())}


def boot_pareto(T, m, keys):
    rng = np.random.default_rng(BOOT_SEED)
    nets = sorted(T.net[(m,) + FT])
    A = {c: np.array([[Q.num(T.net[(m,) + k][n][c]) or 0.0 for n in nets] for k in keys]) for c in ("onmi", "graded", "false_adds", "calib_seconds")}
    F = {kind: np.array([[T.rate(m, k, kind)[n] for n in sorted(T.rate(m, FT, kind))] for k in keys]) for kind in Q.KINDS}
    hit = np.zeros(len(keys))
    for _ in range(BOOT):
        i = rng.integers(0, len(nets), len(nets))
        far = np.max([x[:, rng.integers(0, x.shape[1], x.shape[1])].mean(1) for x in F.values()], axis=0)
        g = A["graded"][:, i].sum(1)
        V = np.stack([-A["onmi"][:, i].mean(1), far, np.where(g > 0, A["false_adds"][:, i].sum(1) / np.maximum(g, 1), 0.0), A["calib_seconds"][:, i].mean(1)], 1)
        le, lt = (V[:, None] <= V[None]).all(2), (V[:, None] < V[None]).any(2)
        hit += ~(le & lt).any(0)
    return dict(zip(keys, hit / BOOT))


# ONMI của mỗi cách tại cùng FAR thực đo: nội suy tuyến tính theo α trên đường (FAR, ONMI) ở B cho trước
def at_far(T, m, rule, b, pol, target):
    pts = sorted((x["far"], x["onmi"]) for x in (T.point(m, (rule, a, b, pol)) for a in ALPHAS))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return float(np.interp(target, xs, ys)) if xs[0] <= target <= xs[-1] else None


def report(a):
    T = Table()
    J = {"tests": {}, "points": {}, "pareto": {}}
    n_ok = sum(bool(jobs.read_ok(path(k, m, n))) for k, n in Q.graphs() for m in Q.MAIN)
    jobs_all = len(Q.graphs()) * len(Q.MAIN)
    rows = Q.read_csv(SCORES) + Q.read_csv(RATES)
    rep = {(r["kind"], r["net_id"], r["method"]): (r["repro_C"] == "True", r["repro_D"] == "True") for r in rows}
    R = ["# Gói 2: FN và NR với cùng α, B, sàn", "", "Sinh bằng `python3 -m experiments.q1_fn_nr report`. Kế hoạch: `PLAN_G2.md`. Cùng phủ gốc, cùng điểm, "
         "sàn 0,5. Một B là một lần chạy lại thuật toán ở cả hai cách. `drop`: bỏ lượt rỗng, mọi lượt rỗng thì không thêm gì; `count`: lượt rỗng tính "
         "là không vượt ngưỡng.", "", "Việc xong: %d/%d. Tái tạo ngưỡng cũ: FN của E22 %d/%d, NR của E34 %d/%d." % (
             n_ok, jobs_all, sum(x for x, _ in rep.values()), len(rep), sum(y for _, y in rep.values()), len(rep)), ""]
    agree = {}
    for pol in POLICIES:
        k = lambda r: (r, *PRIMARY, pol)
        R += ["## So sánh chính, α = 0,02, B = 5, lượt rỗng `%s`: NR − FN" % pol, "", "BH trên 6 thuật toán, trong từng độ đo.", ""]
        for c in ("onmi", "onf1", "omega"):
            res = Q.family({(m, Q.LABEL[c]): Q.pair(T.col(m, k("NR"), c), T.col(m, k("FN"), c)) for m in Q.MAIN})
            J["tests"]["primary_%s_%s" % (pol, c)] = {m: v for (m, _), v in res.items()}
            R += Q.test_table(res, ("thuật toán",)) + [""]
            for (m, _), v in res.items():
                agree.setdefault((c, m), []).append(v["class"] if v else "-")
        R += ["### FAR và FDP ở cùng ô", ""]
        body = []
        for m in Q.MAIN:
            for r in ("FN", "NR"):
                body.append([m, r] + [Q.f(statistics.mean(T.rate(m, k(r), z).values()), 3) + " (%.3f)" % max(T.rate(m, k(r), z).values()) for z in Q.KINDS]
                            + [Q.f(T.fdp(m, k(r)), 3), Q.f(Q.mean(T.col(m, k(r), "added").values()), 1)])
            body.append([m, "FT-1.3"] + [Q.f(statistics.mean(T.rate(m, FT, z).values()), 3) + " (%.3f)" % max(T.rate(m, FT, z).values()) for z in Q.KINDS]
                        + [Q.f(T.fdp(m, FT), 3), Q.f(Q.mean(T.col(m, FT, "added").values()), 1)])
        R += Q.table(["thuật toán", "cách"] + ["FAR " + z for z in Q.KINDS] + ["FDP", "thêm/mạng"], body) + [""]
    R += ["### Hai cách xử lý lượt rỗng có cùng kết luận không", ""]
    R += Q.table(["độ đo", "thuật toán", "drop", "count", "đồng ý"], [[Q.LABEL[c], m, *v, "có" if len(set(v)) == 1 else "KHÔNG"] for (c, m), v in agree.items()]) + [""]
    J["agree"] = {"%s|%s" % k: v for k, v in agree.items()}
    for pol in POLICIES:
        res = Q.family({(m, "α=%g B=%d" % (al, b)): Q.pair(T.col(m, ("NR", al, b, pol), "onmi"), T.col(m, ("FN", al, b, pol), "onmi"))
                        for m in Q.MAIN for al in ALPHAS for b in BS})
        J["tests"]["grid_" + pol] = {"|".join(k): v for k, v in res.items()}
        R += ["## Toàn lưới, ONMI, NR − FN, lượt rỗng `%s` (BH trên 72)" % pol, ""] + Q.test_table(res, ("thuật toán",)) + [""]
        R += ["## ONMI / FAR lớn nhất / FDP theo ô, lượt rỗng `%s`" % pol, ""]
        body = []
        for m in Q.MAIN:
            for r in ("FN", "NR"):
                for b in BS:
                    ps = [T.point(m, (r, al, b, pol)) for al in ALPHAS]
                    for al, p in zip(ALPHAS, ps):
                        J["points"]["%s|%s|%g|%d|%s" % (m, r, al, b, pol)] = p
                    body.append([m, r, b] + ["%.4f / %.3f / %.3f" % (p["onmi"], p["far"], p["fdp"]) for p in ps])
        R += Q.table(["thuật toán", "cách", "B"] + ["α=%g" % x for x in ALPHAS], body) + [""]
        R += ["## ONMI ở cùng FAR thực đo, B = 5, lượt rỗng `%s`" % pol, "", "Nội suy theo α; `-`: FAR đó nằm ngoài khoảng mà cách này đạt được.", ""]
        R += Q.table(["thuật toán", "FAR", "FN", "NR"], [[m, "%.2f" % t, Q.f(at_far(T, m, "FN", 5, pol, t)), Q.f(at_far(T, m, "NR", 5, pol, t))]
                                                        for m in Q.MAIN for t in (0.01, 0.02, 0.03, 0.05)]) + [""]
        keys = [(r, al, b, pol) for r in ("FN", "NR") for al in ALPHAS for b in BS] + [FT]
        R += ["## Biên Pareto (ONMI ↑, FAR lớn nhất ↓, FDP ↓, giây hiệu chỉnh ↓), lượt rỗng `%s`" % pol, "",
              "Trong ngoặc: tần suất nằm trên biên qua %d lần bootstrap theo mạng. FT-1.3 không tốn lượt chạy lại nên luôn trên biên theo thời gian." % BOOT, ""]
        body = []
        for m in Q.MAIN:
            pts = {k: T.point(m, k) for k in keys}
            J["points"].setdefault("%s|FT" % m, pts[FT])
            on, freq = pareto(pts), boot_pareto(T, m, keys)
            J["pareto"]["%s|%s" % (m, pol)] = {name(k): {"on": k in on, "freq": float(freq[k])} for k in keys}
            body.append([m, "; ".join("%s (%.2f)" % (name(k), freq[k]) for k in keys if k in on)])
        R += Q.table(["thuật toán", "trên biên"], body) + [""]
    R += ["## Giây cho mỗi lượt chạy lại (trong lô 5 tiến trình, trung bình theo mạng)", ""]
    body = []
    for m in Q.MAIN:
        x = {r: Q.mean(T.col(m, (r, 0.02, 5, "drop"), "calib_seconds").values()) / 5 for r in ("FN", "NR")}
        body.append([m, Q.f(x["FN"], 1), Q.f(x["NR"], 1)])
    R += Q.table(["thuật toán", "FN", "NR"], body) + ["", "FN phải chấm mọi đỉnh của đồ thị null, NR chỉ chấm các đỉnh rút lại.", ""]
    (Q.OUT / "G2.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    jobs.write_json(Q.OUT / "g2.json", dict(J, status="ok"))
    print("Đã ghi G2.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "report"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    {"run": run, "score": score, "report": report}[a.cmd](a)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "one":
        run_one(*sys.argv[2:])
    else:
        main()
