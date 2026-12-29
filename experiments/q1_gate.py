# Gói 7 (results/q1/PLAN_G7.md): cổng thích nghi theo δ̂ = µ̂w − µ̂t. Cũng chạy lưới (µt; µw) của gói 5 (cùng bản ghi).
#   python3 -m experiments.q1_gate dev         tune2 và grid4 (dữ liệu phát triển)
#   python3 -m experiments.q1_gate choose      chọn cổng theo tiêu chí ghi trước, ghi results/q1/gate_lock.json
#   python3 -m experiments.q1_gate held        fresh4 (chỉ sau khi gate_lock.json đã commit)
#   python3 -m experiments.q1_gate score <dev|held> | report
from __future__ import annotations

import settings as S

import argparse
import statistics
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bench import datasets, jobs
from experiments import explore_calib as CAL, explore_final as FN, explore_post as P, q1_common as Q, q1_ext as X

OUT = Q.OUT / "raw" / "g7"
LOCK = Q.OUT / "gate_lock.json"
DEV = ("tune2", "grid4")
HELD = "fresh4"
FN_RUNS = 5
HARD = (0.02, 0.04, 0.06, 0.08, 0.10)
SOFT = ((0.0, 0.1), (0.0, 0.15), (0.02, 0.1), (0.02, 0.15))
TOL = 0.002      # ô µw <= µt: ONMI trung bình không được kém NR quá mức này, ở mọi thuật toán
FAR_MAX = 0.05
TIE = 0.0005
MARGIN = 0.005   # H2


def lam_of(rule, gate):
    d = gate[1] - gate[0] if gate else 0.0
    kind = rule[0]
    if kind == "NR":
        return 0.0
    if kind == "JOINT":
        return 1.0
    if kind == "HARD":
        return float(d > rule[1])
    a, b = rule[1]
    return float(np.clip((d - a) / (b - a), 0.0, 1.0))


def candidates():
    return [("HARD", t) for t in HARD] + [("SOFT", ab) for ab in SOFT]


def rule_name(r):
    return r[0] if len(r) == 1 else "HARD τ=%g" % r[1] if r[0] == "HARD" else "SOFT [%g; %g]" % r[1]


def path(kind, ds, method, net_id):
    return OUT / kind / ds / method / ("%s.json" % net_id)


def graphs(ds):
    nets = [d["net_id"] for d in datasets.list_networks(ds)]
    first = [d["net_id"] for d in datasets.list_networks(ds) if int(d["replicate"]) == 1]
    if ds == "grid4":  # null một phần ở mỗi ô (µt; µw), chồng lấn (400; 2)
        return [("net", n) for n in nets] + [("pn0.2", d["net_id"]) for d in datasets.list_networks(ds) if (int(d["on"]), int(d["om"])) == (400, 2)]
    if ds == HELD:
        import random
        return ([("net", n) for n in nets] + [("null", n) for n in sorted(random.Random("g7-null").sample(nets, 12))]
                + [(k, n) for k in ("pn0.2", "pn0.5") for n in first])
    return [("net", n) for n in nets]


def run_one(kind, ds, net_id, method):
    S.preload_native_libs()
    t0 = jobs.clock()
    g, _, F = FN.graph_of(kind, ds, net_id)
    cover, err, impl = X.detect(method, g)
    if err and kind == "net":
        raise RuntimeError(err)
    rec = {"status": "ok", "kind": kind, "dataset": ds, "net_id": net_id, "method": method, "n": len(g), "cover": [sorted(c) for c in cover],
           "error": err, "impl": impl, "gate": X.mixing(g, cover), "cells": X.pairs(X.score(g, cover, keys=("C", "JOINT"))),
           "folds": [X.rerun(h, method, mask) for mask, h in X.parts(g)],
           "full": [X.rerun(CAL.null_of(g, CAL.CAL_SEEDS[0] + b), method) for b in range(FN_RUNS)]}
    if F is not None:
        rec["F"] = sorted(F)
    rec["seconds"] = jobs.clock() - t0
    S.check_local_modules()
    X.save(path(kind, ds, method, net_id), rec)
    print("[DONE]", kind, ds, net_id, method, "%.0f s" % rec["seconds"], flush=True)


def run(sets, workers):
    todo = [(k, ds, n, m) for ds in sets for k, n in graphs(ds) for m in Q.MAIN if not jobs.read_ok(path(k, ds, m, n))]
    X.stop_if(X.run_jobs("experiments.q1_gate", todo, lambda j: path(j[0], j[1], j[3], j[2]), "q1_g7_" + "_".join(sets), workers,
                         lambda j: S.LOGS / "q1" / "g7" / ("%s.log" % "_".join(j))))


# ---------------------------------------------------------------- áp quy tắc ngoại tuyến
def apply(rec, rule):
    if rule[0] == "FT13":
        return FN.Q05, X.adds(rec["cells"], FN.Q05)
    if rule[0] == "FN":  # (tên, B, α, cách xử lý lượt rỗng)
        t = X.threshold(rec["full"][:rule[1]], 0.0, rule[2], rule[3])
        return t, X.adds(rec["cells"], t)
    lam = lam_of(rule, rec["gate"])
    t = X.threshold(rec["folds"], lam)
    return t, X.adds(rec["cells"], t, lam)


FIXED = {"NR": ("NR",), "JOINT": ("JOINT",), "FT13": ("FT13",), "FN": ("FN", 2, CAL.ALPHA, "count"), "FN5": ("FN", 5, FN.ALPHA, "count"),
         "FN5_DROP": ("FN", 5, FN.ALPHA, "drop")}


def rules_for(ds):
    out = dict(FIXED)
    if ds == HELD:
        out["GATE"] = locked()
    else:
        out.update({rule_name(r): r for r in candidates()})
    return out


def _score(job):
    from experiments import q2_supplement as Q2
    kind, ds, net_id, method = job
    S.preload_native_libs()
    rec = jobs.read_ok(path(kind, ds, method, net_id))
    if not rec:
        return []
    g, truth, _ = FN.graph_of("net", ds, net_id) if kind == "net" else (None, None, None)
    cover = [set(c) for c in rec["cover"]]
    F = set(rec.get("F", ()))
    memo, rows = {}, []
    delta = rec["gate"][1] - rec["gate"][0] if rec["gate"] else None
    for name, rule in [("base", None)] + list(rules_for(ds).items()):
        t, add = (None, []) if rule is None else apply(rec, rule)
        key = tuple(sorted(add))
        if key not in memo:
            if kind == "net":
                graded, wrong = P.false_adds(truth, cover, add) if add else (0, 0)
                memo[key] = dict(Q2.evaluate_cover(ds, g, Q.with_adds(cover, add), truth), added=len(add), graded=graded, false_adds=wrong,
                                 fdp=wrong / graded if graded else 0.0)
            else:
                memo[key] = {"far": len({u for u, _ in add if u in F}) / len(F), "added": len(add)}
        rows.append({"kind": kind, "dataset": ds, "net_id": net_id, "method": method, "rule": name, "delta": delta,
                     "threshold": None if t is None else Q.fin(t), "lam": lam_of(rule, rec["gate"]) if rule and rule[0] not in ("FT13", "FN") else None, **memo[key]})
    return rows


def scores_path(part):
    return Q.OUT / ("scores_g7_%s.csv" % part)


def score(part, workers):
    js = [(k, ds, n, m) for ds in (DEV if part == "dev" else (HELD,)) for k, n in graphs(ds) for m in Q.MAIN]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for x in pool.map(_score, js, chunksize=4) for r in x]
    Q.write_csv(scores_path(part), rows)
    print("Đã chấm gói 7, %s: %d dòng" % (part, len(rows)))


class Table:
    def __init__(self, part):
        self.rows = Q.read_csv(scores_path(part))
        self.reg = {}
        for ds in DEV if part == "dev" else (HELD,):
            for d in datasets.list_networks(ds):
                self.reg[d["net_id"]] = (float(d["mu"]), float(d["mu_w"]))
        self.at = {}
        for r in self.rows:
            self.at.setdefault((r["kind"], r["method"], r["rule"]), {})[r["net_id"]] = r

    def col(self, m, rule, c, keep=lambda z: True, kind="net", ds=None):
        return {n: Q.num(r[c]) for n, r in self.at.get((kind, m, rule), {}).items() if keep(self.reg[n]) and (ds is None or r["dataset"] == ds)}

    def pooled(self, m, rule, keep=lambda z: True):
        rs = [r for n, r in self.at.get(("net", m, rule), {}).items() if keep(self.reg[n])]
        g = sum(int(r["graded"]) for r in rs)
        return sum(int(r["false_adds"]) for r in rs) / g if g else None


HIGH = lambda z: z[1] > z[0]
LOW = lambda z: z[1] <= z[0]


def measure(T, rule):
    low = {m: Q.mean(T.col(m, rule, "onmi", LOW).values()) - Q.mean(T.col(m, "NR", "onmi", LOW).values()) for m in Q.MAIN}
    far = {m: Q.mean(T.col(m, rule, "far", kind="pn0.2").values()) for m in Q.MAIN}
    high = {m: Q.mean(T.col(m, rule, "onmi", HIGH).values()) for m in Q.MAIN}
    fdp = {m: Q.mean(T.col(m, rule, "fdp", HIGH).values()) for m in Q.MAIN}
    return {"low_diff": low, "far": far, "high_onmi": high, "high_fdp": fdp, "goal": statistics.mean(high.values()),
            "ok_low": min(low.values()) >= -TOL, "ok_far": max(far.values()) <= FAR_MAX}


def choose(a):
    T = Table("dev")
    names = {rule_name(r): r for r in candidates()}
    res = {n: measure(T, n) for n in ["NR", "JOINT"] + list(names)}
    ok = [n for n in names if res[n]["ok_low"] and res[n]["ok_far"]]
    if not ok:
        raise SystemExit("không ứng viên nào đạt điều kiện")
    top = max(res[n]["goal"] for n in ok)
    # hòa trong TIE: cổng cứng trước, rồi ngưỡng τ lớn hơn (ít can thiệp hơn)
    pick = sorted((n for n in ok if res[n]["goal"] >= top - TIE), key=lambda n: (names[n][0] != "HARD", -names[n][1] if names[n][0] == "HARD" else 0))[0]
    jobs.write_json(LOCK, {"status": "ok", "rule": list(names[pick]), "name": pick, "eligible": ok, "candidates": res})
    for n, x in res.items():
        print("%-18s mục tiêu %.4f | ô thấp kém nhất %+.4f | FAR lớn nhất %.3f | %s" % (
            n, x["goal"], min(x["low_diff"].values()), max(x["far"].values()), "đạt" if x["ok_low"] and x["ok_far"] else "loại"))
    print("CHỌN:", pick)


def locked():
    r = jobs.read_ok(LOCK)["rule"]
    return (r[0], tuple(r[1]) if isinstance(r[1], list) else r[1])


# cổng phải được commit trước khi có dữ liệu giữ riêng
def lock_is_committed():
    q = lambda *c: subprocess.run(["git", *c], cwd=S.ROOT, capture_output=True, text=True).stdout.strip()
    rel = str(LOCK.relative_to(S.ROOT))
    return bool(q("ls-files", rel)) and not q("status", "--porcelain", "--", rel, "experiments/q1_gate.py", "experiments/q1_ext.py")


def held(a):
    if not lock_is_committed():
        raise SystemExit("gate_lock.json hoặc mã của cổng chưa commit: không chạy tập giữ riêng")
    run((HELD,), a.workers)


# ---------------------------------------------------------------- báo cáo
# bảng kiểm định một cột tên; words đổi chữ kết luận khi giá trị nhỏ là tốt
def one_table(res, words=None):
    R = Q.test_table({k[0]: dict(v, **{"class": (words or {}).get(v["class"], v["class"])}) for k, v in res.items()}, ())
    return [R[0].replace("so sánh", "thuật toán", 1)] + R[1:]


def report(a):
    from experiments.q1_dotccm import WHO
    L_ = jobs.read_ok(LOCK)
    J = {"status": "ok", "lock": L_["name"], "tests": {}, "far": {}, "dev": L_["candidates"]}
    R = ["# Gói 7: cổng thích nghi", "", "Sinh bằng `python3 -m experiments.q1_gate report`. Kế hoạch: `PLAN_G7.md`; lý thuyết: `THEORY.md`.", "",
         "## Chọn cổng trên dữ liệu phát triển (tune2 và lưới 5 × 5)", "",
         "Mục tiêu: ONMI trung bình ở các ô µw > µt. Điều kiện: ONMI ở các ô µw ≤ µt không kém NR quá %g ở mọi thuật toán, FAR trên null 20%% ≤ %g." % (TOL, FAR_MAX), ""]
    R += Q.table(["quy tắc", "ONMI, µw > µt", "FDP, µw > µt", "hiệu thấp nhất, µw ≤ µt", "FAR lớn nhất", "đạt"],
                 [[n, Q.f(x["goal"]), Q.f(statistics.mean(x["high_fdp"].values()), 3), "%+.4f" % min(x["low_diff"].values()), Q.f(max(x["far"].values()), 3),
                   "mốc" if n in ("NR", "JOINT") else "có" if n in L_["eligible"] else "không"] for n, x in L_["candidates"].items()])
    R += ["", "**Khóa: %s.**" % L_["name"], ""]
    T = Table("held")
    done = [(k, n, m) for k, n in graphs(HELD) for m in Q.MAIN]
    R += ["## Tập giữ riêng fresh4 (100 mạng, seed mới, sinh sau khi khóa)", "", "Việc xong: %d/%d." % (sum(bool(jobs.read_ok(path(k, HELD, m, n))) for k, n, m in done), len(done)), ""]
    # H1
    R += ["### H1. Ở các ô µw > µt, cổng giảm FDP phần thêm so với NR", "", "FDP theo từng mạng (0 khi không thêm gì). BH trên 6 thuật toán.", ""]
    res = Q.family({(WHO[m],): Q.pair(T.col(m, "GATE", "fdp", HIGH), T.col(m, "NR", "fdp", HIGH)) for m in Q.MAIN})
    J["tests"]["H1"] = {k[0]: v for k, v in res.items()}
    R += one_table(res, {"kém": "thấp hơn", "hơn": "cao hơn"}) + ["", "Hiệu âm là tốt. ONMI ở cùng các ô:", ""]
    res = Q.family({(WHO[m],): Q.pair(T.col(m, "GATE", "onmi", HIGH), T.col(m, "NR", "onmi", HIGH)) for m in Q.MAIN})
    J["tests"]["H1_onmi"] = {k[0]: v for k, v in res.items()}
    R += one_table(res) + [""]
    res = Q.family({(WHO[m],): Q.pair(T.col(m, "GATE", "onmi", HIGH), T.col(m, "base", "onmi", HIGH)) for m in Q.MAIN})
    J["tests"]["H1_base"] = {k[0]: v for k, v in res.items()}
    R += ["Cổng so với phủ gốc ở cùng các ô, ONMI (tính thêm, không có trong kế hoạch):", ""] + one_table(res) + [""]
    # H2
    R += ["### H2. Ở các ô µw ≤ µt, ONMI của cổng không kém NR quá %g" % MARGIN, ""]
    body = []
    for m in Q.MAIN:
        r = Q.pair(T.col(m, "GATE", "onmi", LOW), T.col(m, "NR", "onmi", LOW))
        good = r["ci"][0] > -MARGIN
        J["tests"].setdefault("H2", {})[WHO[m]] = dict(r, noninferior=good)
        body.append([WHO[m], "%+.4f" % r["diff"], "[%+.4f; %+.4f]" % r["ci"], "đạt" if good else "KHÔNG", r["n"]])
    R += Q.table(["thuật toán", "hiệu ONMI", "CI 95%", "không kém", "mạng"], body) + [""]
    # H3
    R += ["### H3. FAR trung bình ≤ %g trên cả ba loại null" % FAR_MAX, "", "Trung bình (lớn nhất) theo đồ thị.", ""]
    names = ("NR", "GATE", "JOINT", "FT13", "FN", "FN5", "FN5_DROP")
    body = []
    for kind in Q.KINDS:
        for m in Q.MAIN:
            row = [kind, WHO[m]]
            for r in names:
                x = list(T.col(m, r, "far", kind=kind).values())
                J["far"]["%s|%s|%s" % (kind, m, r)] = {"mean": statistics.mean(x), "max": max(x), "n": len(x)}
                row.append("%.3f (%.3f)" % (statistics.mean(x), max(x)))
            body.append(row)
    R += Q.table(["null", "thuật toán"] + list(names), body) + [""]
    # toàn tập: lặp lại so sánh của bài trên dữ liệu mới
    for x, y, why in (("GATE", "NR", "cổng so với NR"), ("GATE", "base", "cổng so với phủ gốc (tính thêm)"), ("NR", "base", "NR so với phủ gốc"), ("NR", "FT13", "NR so với FT-1.3"), ("GATE", "FT13", "cổng so với FT-1.3"),
                      ("NR", "FN5", "NR so với FN, α = 0,02, B = 5, count"), ("NR", "FN5_DROP", "NR so với FN, α = 0,02, B = 5, drop")):
        res = Q.family({(WHO[m],): Q.pair(T.col(m, x, "onmi"), T.col(m, y, "onmi")) for m in Q.MAIN})
        J["tests"]["%s-%s" % (x, y)] = {k[0]: v for k, v in res.items()}
        R += ["### ONMI, 100 mạng: %s" % why, ""] + one_table(res) + [""]
    cells = sorted(set(T.reg.values()))
    for c, lab in (("onmi", "ONMI"), ("fdp", "FDP phần thêm, trung bình theo mạng")):
        show = ("base", "NR", "GATE", "JOINT", "FT13") if c == "onmi" else ("NR", "GATE", "JOINT", "FT13")
        R += ["### %s theo ô (µt; µw): %s" % (lab, " / ".join(show)), ""]
        R += Q.table(["thuật toán"] + ["(%g; %g)" % z for z in cells],
                     [[WHO[m]] + [" / ".join(Q.f(Q.mean(T.col(m, r, c, lambda q, z=z: q == z).values()), 3) for r in show) for z in cells] for m in Q.MAIN]) + [""]
    R += ["### Tỉ lệ mạng mà cổng bật (λ > 0) theo ô", ""]
    R += Q.table(["thuật toán"] + ["(%g; %g)" % z for z in cells],
                 [[WHO[m]] + [Q.f(statistics.mean(float(v > 0) for v in T.col(m, "GATE", "lam", lambda q, z=z: q == z).values()), 2) for z in cells] for m in Q.MAIN]) + [""]
    (Q.OUT / "G7.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    jobs.write_json(Q.OUT / "g7.json", J)
    print("Đã ghi G7.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dev", "choose", "held", "score", "report"))
    ap.add_argument("part", nargs="?", default="dev", choices=("dev", "held"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    {"dev": lambda a: run(DEV, a.workers), "choose": choose, "held": held, "score": lambda a: score(a.part, a.workers), "report": report}[a.cmd](a)


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "one":
        run_one(*sys.argv[2:])
    else:
        main()
