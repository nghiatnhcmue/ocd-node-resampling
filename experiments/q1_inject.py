# Gói 3 (results/q1/PLAN_G3.md): che mức thuộc của đỉnh thật sự chồng lấn rồi đo khả năng khôi phục, tách unassigned và overlap.
#   python3 -m experiments.q1_inject oracle      phủ nền là nhãn thật bị che
#   python3 -m experiments.q1_inject detector    phủ nền là phủ của 6 thuật toán (cần gói 2 xong, để có ngưỡng FN công bằng)
#   python3 -m experiments.q1_inject count       bổ sung sau khi xem gói 2: FN và NR với lượt rỗng `count`, ba thuật toán có lượt rỗng
#   python3 -m experiments.q1_inject score | report
from __future__ import annotations

import settings as S

import argparse
import sys
import zlib

import numpy as np

from bench import datasets, jobs
from experiments import explore_calib as CAL, explore_final as FN, explore_post as P, explore_refine as RF, q1_common as Q

OUT = Q.OUT / "raw" / "g3"
SCORES = Q.OUT / "scores_g3.csv"
RATES = (0.1, 0.2, 0.3, 0.5)
# cơ chế: uniform che đều trên các mức thuộc; one che đúng một mức ở mỗi đỉnh được chọn; all che hết mức của đỉnh được chọn
MECHS = {"uniform": 5, "one": 3, "all": 3}
DET_SEEDS = 3
SEED = 53000
B = 5
RULES = ("NR", "FN", "FT", "RAWP", "FRAC", "LFM", "CAS", "TOP1")
LABEL = {"NR": "NR", "FN": "FN", "FT": "FT-1.3", "RAWP": "RAWP", "FRAC": "FRAC", "LFM": "LFM", "CAS": "CAS+", "TOP1": "TOP1"}
STRATA = ("unassigned", "overlap")
SAVED = ("NR", "FN", "FT")


def path(base, net_id):
    return OUT / base / ("%s.json" % net_id)


def nets():
    return [d["net_id"] for d in datasets.list_networks(Q.DS) if int(d["on"]) > 0]


# pool: danh sách (đỉnh, cộng đồng) được phép che. uniform: tỉ lệ tính trên số mức thuộc; one, all: tỉ lệ tính trên số đỉnh
def hide(pool, rate, mech, rng):
    pool = sorted(pool)
    if mech == "uniform":
        k = int(round(rate * len(pool)))
        return {pool[i] for i in rng.choice(len(pool), k, replace=False)}
    by = {}
    for u, j in pool:
        by.setdefault(u, []).append(j)
    nodes = sorted(by)
    out = set()
    for i in rng.choice(len(nodes), int(round(rate * len(nodes))), replace=False):
        u = nodes[i]
        out |= {(u, j) for j in by[u]} if mech == "all" else {(u, by[u][rng.integers(len(by[u]))])}
    return out


def remove(cover, hidden):
    out = [set(c) for c in cover]
    for u, j in hidden:
        out[j].discard(u)
    return out


def rng_of(net_id, base, mech, rate, seed):
    return np.random.default_rng([SEED, zlib.crc32(("%s|%s|%s" % (net_id, base, mech)).encode()), int(round(100 * rate)), seed])


def overlap_nodes(truth):
    cnt = {}
    for c in truth:
        for u in c:
            cnt[u] = cnt.get(u, 0) + 1
    return {u for u, k in cnt.items() if k >= 2}


# tầng của từng đỉnh bị che, xét sau khi che
def strata(cover, hidden):
    has = set().union(*cover) if cover else set()
    return {u: "overlap" if u in has else "unassigned" for u, _ in hidden}


# is_true(u, j): mức thuộc đúng nhưng không nằm trong tập bị che (chỉ có ở phủ của thuật toán), đếm riêng
def grade(adds, hidden, st, is_true):
    out = {"hidden": {s: 0 for s in STRATA}, "tp": {s: 0 for s in STRATA}, "fp": {s: 0 for s in STRATA + ("other",)}, "bonus": 0}
    for u, _ in hidden:
        out["hidden"][st[u]] += 1
    for u, j in adds:
        if (u, j) in hidden:
            out["tp"][st[u]] += 1
        elif is_true(u, j):
            out["bonus"] += 1
        else:
            out["fp"][st.get(u, "other")] += 1
    return out


# recall khi biết trước số mức bị che của từng đỉnh: lấy đúng k ô điểm cao nhất (đo riêng khả năng xếp hạng, không dính ngưỡng)
def recall_at_k(sc, hidden, st):
    if sc is None:
        return {k: {s: 0 for s in STRATA} for k in ("C", "PRAW", "FRAC")}
    ids = {u: i for i, u in enumerate(sc["nodes"])}
    want = {}
    for u, j in hidden:
        want.setdefault(u, set()).add(j)
    out = {}
    for name, k in (("C", "C"), ("PRAW", "PRAW_C"), ("FRAC", "FRAC_C")):
        hit = {s: 0 for s in STRATA}
        for u, js in want.items():
            x = sc[k][ids[u]]
            for c in np.argsort(-x, kind="stable")[:len(js)]:
                if np.isfinite(x[c]) and x[c] > 0 and sc["keep"][c] in js:
                    hit[st[u]] += 1
        out[name] = hit
    return out


def adds_of(g, cover, sc, th):
    out = {"NR": Q.adds_at(sc, th["NR"]), "FN": Q.adds_at(sc, th["FN"]), "FT": Q.adds_at(sc, FN.Q05), "RAWP": Q.adds_at(sc, th["RAWP"], "PRAW_C"),
           "FRAC": Q.adds_at(sc, th["FRAC"], "FRAC_C"), "LFM": Q.adds_at(sc, 0.5, "LFM")}
    more = RF.cas(g, cover, jobs.read_ok(RF.TAU_FILE)["CAS_ADD"])
    out["CAS"] = [(u, j) for j, c in enumerate(more) for u in sorted(c - cover[j])]
    # TOP1: đỉnh không còn cộng đồng nào vào cộng đồng nhận tỉ lệ strength lớn nhất, không ngưỡng
    out["TOP1"] = []
    if sc is None:  # không cộng đồng nào có cỡ 2..n/2 (Infomap gộp cả đồ thị): mọi cách dựa trên điểm đều không thêm
        return out
    has = set().union(*cover)
    x = sc["FRAC_C"]
    out["TOP1"] = [(u, sc["keep"][int(x[i].argmax())]) for i, u in enumerate(sc["nodes"]) if u not in has and x[i].max() > 0]
    return out


# hiệu chỉnh với phủ cố định: phủ của phần f là phủ nền bỏ các đỉnh của phần đó. NR rút lại phần f, FN rút lại cả đồ thị;
# hai bên cùng phủ, cùng tập đỉnh được chấm, cùng B
def calibrate(cover, folds, nulls, nodes):
    fl = P.floors()
    tops = {"NR": [], "FN": [], "RAWP": [], "FRAC": []}
    for (mask, h), z in zip(folds, nulls):
        F = {nodes[i] for i in np.nonzero(mask)[0]}
        c = [x - F for x in cover]
        a, b = Q.fast_scores(h, c, rows=mask, extras=True), Q.fast_scores(z, c, rows=mask)
        for k, sc, key in (("NR", a, "C"), ("FN", b, "C"), ("RAWP", a, "PRAW_C"), ("FRAC", a, "FRAC_C")):
            tops[k] += [float(v) for v in sc[key].max(1)[mask] if np.isfinite(v)]
    n = len(nodes)
    return {k: Q.cut(v, n, FN.ALPHA, Q.FLOOR if k in ("NR", "FN") else fl["PRAW_C" if k == "RAWP" else "FRAC_C"]) for k, v in tops.items()}


def record(g, cover, hidden, th, is_true, **info):
    st = strata(cover, hidden)
    sc = Q.fast_scores(g, cover, extras=True)
    adds = adds_of(g, cover, sc, th)
    return dict(info, n_hidden=len(hidden), nodes={s: sum(v == s for v in st.values()) for s in STRATA},
                thresholds={k: Q.fin(v) for k, v in th.items()}, grade={r: grade(adds[r], hidden, st, is_true) for r in RULES},
                at_k=recall_at_k(sc, hidden, st), hidden=sorted([int(u), int(j)] for u, j in hidden),
                adds={r: [[int(u), int(j)] for u, j in adds[r]] for r in SAVED})


def oracle_one(net_id, only=None):
    S.preload_native_libs()
    g, truth, _ = FN.graph_of("net", Q.DS, net_id)
    nodes = sorted(g)
    over = overlap_nodes(truth)
    pool = [(u, j) for j, c in enumerate(truth) for u in c if u in over]
    folds = list(Q.fold_graphs(g))
    nulls = [CAL.null_of(g, CAL.CAL_SEEDS[0] + b) for b in range(B)]
    t0 = jobs.clock()
    out = []
    todo = [(m, r, s) for m, k in MECHS.items() for r in RATES for s in range(k)]
    for m, r, s in todo[:only]:
        hidden = hide(pool, r, m, rng_of(net_id, "oracle", m, r, s))
        cover = remove(truth, hidden)
        th = calibrate(cover, folds, nulls, nodes)
        out.append(record(g, cover, hidden, th, lambda u, j: False, mech=m, rate=r, seed=s))
    S.check_local_modules()
    if only is None:
        jobs.write_json(path("oracle", net_id), {"status": "ok", "base": "oracle", "net_id": net_id, "pool": len(pool), "nodes": len(over),
                                                 "seconds": jobs.clock() - t0, "cases": out})
    print("[DONE] oracle", net_id, len(out), round(jobs.clock() - t0, 1), flush=True)
    return out


# ngưỡng của gói 2 (FN) và của E34 (NR, RAWP, FRAC): thuật toán đã chạy lại trên đồ thị null, không phụ thuộc mức bị che
def detector_thresholds(net_id, method):
    from experiments import q1_fn_nr as G2
    ref = jobs.read_ok(FN.path("net", Q.DS, method, net_id))
    rec = jobs.read_ok(G2.path("net", method, net_id))
    if not rec:
        raise RuntimeError("chưa có gói 2: %s %s" % (method, net_id))
    t = ref["thresholds"]
    return {"NR": Q.unfin(t["D"]), "FN": Q.threshold(rec["full"][:B], FN.ALPHA, "drop"), "RAWP": Q.unfin(t["PRAW_D"]), "FRAC": Q.unfin(t["FRAC_D"])}


# cộng đồng thật giao nhiều nhất với mỗi cộng đồng tìm được, như explore_post.false_adds; tính trên phủ chưa che
def match(truth, cover):
    return [max(range(len(truth)), key=lambda i: len(truth[i] & c)) if c else -1 for c in cover]


def detector_one(net_id, method):
    S.preload_native_libs()
    g, truth, _ = FN.graph_of("net", Q.DS, net_id)
    full = [set(c) for c in jobs.read_ok(FN.path("net", Q.DS, method, net_id))["cover"]]
    th = detector_thresholds(net_id, method)
    best = match(truth, full)
    over = overlap_nodes(truth)
    pool = [(u, j) for j, c in enumerate(full) for u in c if best[j] >= 0 and u in over and u in truth[best[j]]]
    t0 = jobs.clock()
    out = []
    for r in RATES:
        for s in range(DET_SEEDS):
            hidden = hide(pool, r, "uniform", rng_of(net_id, method, "uniform", r, s)) if pool else set()
            if not hidden:
                continue
            cover = remove(full, hidden)
            out.append(record(g, cover, hidden, th, lambda u, j: best[j] >= 0 and u in truth[best[j]], mech="uniform", rate=r, seed=s))
    S.check_local_modules()
    jobs.write_json(path("det_" + method, net_id), {"status": "ok", "base": method, "net_id": net_id, "pool": len(pool),
                                                    "seconds": jobs.clock() - t0, "cases": out})
    print("[DONE]", method, net_id, len(out), round(jobs.clock() - t0, 1), flush=True)


# bổ sung: ngưỡng FN, NR khi lượt rỗng tính là không vượt; cùng các mức bị che như detector_one
EMPTY = ("oslom", "infomap", "slpa")


def count_one(net_id, method):
    from experiments import q1_fn_nr as G2
    S.preload_native_libs()
    g, truth, _ = FN.graph_of("net", Q.DS, net_id)
    ref, rec = jobs.read_ok(FN.path("net", Q.DS, method, net_id)), jobs.read_ok(G2.path("net", method, net_id))
    full = [set(c) for c in ref["cover"]]
    best = match(truth, full)
    runs = G2.runs_of(rec, ref)
    th = {k: Q.threshold(runs[k][:B], FN.ALPHA, "count") for k in ("FN", "NR")}
    old = detector_thresholds(net_id, method)
    out = []
    for c in jobs.read_ok(path("det_" + method, net_id))["cases"]:
        hidden = {tuple(x) for x in c["hidden"]}
        cover = remove(full, hidden)
        sc, st = Q.fast_scores(g, cover), strata(cover, hidden)
        if any({tuple(x) for x in c["adds"][k]} != set(Q.adds_at(sc, old[k])) for k in ("FN", "NR")):
            raise RuntimeError("không tái tạo được %s %s" % (method, net_id))
        out.append({"mech": c["mech"], "rate": c["rate"], "seed": c["seed"],
                    "grade": {k: grade(Q.adds_at(sc, t), hidden, st, lambda u, j: best[j] >= 0 and u in truth[best[j]]) for k, t in th.items()}})
    S.check_local_modules()
    jobs.write_json(path("cnt_" + method, net_id), {"status": "ok", "base": "cnt_" + method, "net_id": net_id,
                                                    "thresholds": {k: Q.fin(v) for k, v in th.items()}, "cases": out})
    print("[DONE] count", method, net_id, len(out), flush=True)


def launch(a, todo, name):
    jobs.run("experiments.q1_inject", todo, workers=a.workers, name=name, time_limit=Q.TIME_LIMIT,
             on_fail=lambda j, rc, s: jobs.failure(path(j[0] if j[0] == "oracle" or j[0].startswith("cnt_") else "det_" + j[0], j[1]), rc, s, Q.TIME_LIMIT, base=j[0], net_id=j[1]),
             log_of=lambda j: S.LOGS / "q1" / "g3" / ("%s.log" % "_".join(j)))


def oracle(a):
    launch(a, [("oracle", n) for n in nets() if not jobs.read_ok(path("oracle", n))], "q1_g3_oracle")


def count(a):
    launch(a, [("cnt_" + m, n) for n in nets() for m in EMPTY if not jobs.read_ok(path("cnt_" + m, n))], "q1_g3_count")


def detector(a):
    launch(a, [(m, n) for n in nets() for m in Q.MAIN if not jobs.read_ok(path("det_" + m, n))], "q1_g3_det")


# ---------------------------------------------------------------- chấm
# P, R, F1; tầng "all" gồm cả mức thêm sai ở đỉnh không bị che
def prf(gr, st):
    ss = STRATA if st == "all" else (st,)
    h, tp = sum(gr["hidden"][s] for s in ss), sum(gr["tp"][s] for s in ss)
    fp = sum(gr["fp"][s] for s in ss) + (gr["fp"]["other"] if st == "all" else 0)
    if not h:
        return None
    return {"hidden": h, "tp": tp, "fp": fp, "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / h, "f1": 2 * tp / (2 * tp + fp + h - tp)}


def score(a):
    rows = []
    for base in ["oracle"] + list(Q.MAIN):
        for n in nets():
            rec = jobs.read_ok(path(base if base == "oracle" else "det_" + base, n))
            for c in rec["cases"] if rec else []:
                for r in RULES:
                    for st in ("all",) + STRATA:
                        x = prf(c["grade"][r], st)
                        if x:
                            at = {k: sum(v[s] for s in (STRATA if st == "all" else (st,))) / x["hidden"] for k, v in c["at_k"].items()}
                            rows.append({"base": base, "net_id": n, "mech": c["mech"], "rate": c["rate"], "seed": c["seed"], "rule": r, "stratum": st, **x,
                                         "fp_other": c["grade"][r]["fp"]["other"], "bonus": c["grade"][r]["bonus"],
                                         "atk_C": at["C"], "atk_PRAW": at["PRAW"], "atk_FRAC": at["FRAC"], "threshold": c["thresholds"].get(r)})
    Q.write_csv(SCORES, rows)
    print("Đã chấm gói 3: %d dòng" % len(rows))


# ---------------------------------------------------------------- báo cáo
class Table:
    def __init__(self):
        self.d = {}
        for r in Q.read_csv(SCORES):
            self.d.setdefault((r["base"], r["mech"], float(r["rate"]), r["rule"], r["stratum"]), {}).setdefault(r["net_id"], []).append(r)

    # trung bình theo seed trong từng mạng
    def col(self, key, c):
        return {n: Q.mean(Q.num(r[c]) for r in rs) for n, rs in self.d.get(key, {}).items()}

    def mean(self, key, c):
        return Q.mean(self.col(key, c).values())


def prf_table(T, base, mech, st):
    body = []
    for r in RULES:
        row = [LABEL[r]]
        for q in RATES:
            k = (base, mech, q, r, st)
            row.append(" / ".join(Q.f(T.mean(k, c), 3) for c in ("precision", "recall", "f1")) if k in T.d else "-")
        body.append(row)
    return Q.table(["cách"] + ["che %d%%" % (100 * q) for q in RATES], body)


# F1 tầng all của FN, NR với lượt rỗng `count`; kiểm định NR − FN, BH trên 12 phép
def count_part(T, J):
    X = {}
    for m in EMPTY:
        for n in nets():
            rec = jobs.read_ok(path("cnt_" + m, n))
            for c in rec["cases"] if rec else []:
                for k, gr in c["grade"].items():
                    X.setdefault((m, c["rate"], k), {}).setdefault(n, []).append((prf(gr, "all"), gr["fp"]["other"]))
    if not X:
        return []
    col = lambda k, f: {n: Q.mean(f(v) for v in vs) for n, vs in X[k].items()}
    f1 = lambda v: v[0]["f1"]
    R = ["### Bổ sung: FN và NR với lượt rỗng `count`", "", "Thêm sau khi gói 2 cho thấy kết luận về OSLOM, Infomap, SLPA đổi theo cách xử lý lượt rỗng; ba thuật toán kia không có lượt rỗng "
         "trên 100 mạng gốc. Các mức bị che giữ nguyên. Ô bảng: precision / recall / F1 tầng `all`; cột cuối là số mức sai ở đỉnh không bị che khi che 30%.", ""]
    body = []
    for m in EMPTY:
        for k in ("FN", "NR"):
            row = [" / ".join(Q.f(Q.mean(col((m, q, k), lambda v, c=c: v[0][c]).values()), 3) for c in ("precision", "recall", "f1")) for q in RATES]
            body.append([m, k] + row + [Q.f(Q.mean(col((m, 0.3, k), lambda v: v[1]).values()), 1)])
            for q in RATES:
                J["mean"]["%s|uniform|%s|%s_count|all" % (m, q, k)] = {"f1": Q.mean(col((m, q, k), f1).values()), "fp_other": Q.mean(col((m, q, k), lambda v: v[1]).values())}
    R += Q.table(["thuật toán", "cách"] + ["che %d%%" % (100 * q) for q in RATES] + ["sai ngoài"], body) + [""]
    res = Q.family({(m, "%d%%" % (100 * q), "NR − FN"): Q.pair(col((m, q, "NR"), f1), col((m, q, "FN"), f1)) for m in EMPTY for q in RATES})
    J["tests"]["detector_count"] = {"|".join(k): v for k, v in res.items()}
    return R + Q.test_table(res, ("thuật toán", "che")) + [""]


def report(a):
    T = Table()
    J = {"mean": {}, "tests": {}}
    for k in T.d:
        J["mean"]["|".join(map(str, k))] = {c: T.mean(k, c) for c in ("precision", "recall", "f1", "fp_other", "bonus", "hidden")}
    done = {b: sum(bool(jobs.read_ok(path(b if b == "oracle" else "det_" + b, n))) for n in nets()) for b in ["oracle"] + list(Q.MAIN)}
    R = ["# Gói 3: khôi phục mức thuộc bị che", "", "Sinh bằng `python3 -m experiments.q1_inject report`. Kế hoạch: `PLAN_G3.md`. 80 mạng fresh3 có chồng lấn; "
         "chỉ che mức thuộc của đỉnh thật sự chồng lấn. Ô bảng: precision / recall / F1, trung bình theo seed rồi theo mạng.", "",
         "Việc xong: " + ", ".join("%s %d/%d" % (b, v, len(nets())) for b, v in done.items()), "",
         "`unassigned`: đỉnh không còn cộng đồng nào sau khi che; `overlap`: đỉnh còn ít nhất một. Tầng `all` tính cả mức thêm sai ở đỉnh không bị che, "
         "hai tầng kia chỉ xét các đỉnh bị che. Cách không thêm gì thì precision tính bằng 0 (TOP1 ở tầng `overlap`).", ""]
    R += ["## Phủ nền là nhãn thật", ""]
    for mech, sts in (("uniform", ("all",) + STRATA), ("one", ("overlap",)), ("all", ("unassigned",))):
        for st in sts:
            R += ["### Cơ chế `%s`, tầng `%s`" % (mech, st), ""] + prf_table(T, "oracle", mech, st) + [""]
    R += ["### NR so với từng cách: F1, cơ chế `uniform`", "", "Wilcoxon theo mạng, BH trên 28 phép trong từng tầng.", ""]
    for st in ("all",) + STRATA:
        res = Q.family({("%d%%" % (100 * q), "NR − " + LABEL[r]): Q.pair(T.col(("oracle", "uniform", q, "NR", st), "f1"), T.col(("oracle", "uniform", q, r, st), "f1"))
                        for q in RATES for r in RULES if r != "NR"})
        J["tests"]["oracle_" + st] = {"|".join(k): v for k, v in res.items()}
        R += ["Tầng `%s`:" % st, ""] + Q.test_table(res, ("che",)) + [""]
    R += ["### Xếp hạng khi biết trước số mức bị che của từng đỉnh (recall@k), cơ chế `uniform`", ""]
    R += Q.table(["tầng", "điểm"] + ["che %d%%" % (100 * q) for q in RATES],
                 [[st, lab] + [Q.f(T.mean(("oracle", "uniform", q, "NR", st), "atk_" + c), 3) for q in RATES]
                  for st in ("all",) + STRATA for c, lab in (("C", "C (của NR, FN, FT)"), ("PRAW", "p thô"), ("FRAC", "tỉ lệ strength"))]) + [""]
    R += ["### Số mức thêm sai ở đỉnh không bị che, trung bình mỗi mạng", ""]
    R += Q.table(["cách"] + ["che %d%%" % (100 * q) for q in RATES],
                 [[LABEL[r]] + [Q.f(T.mean(("oracle", "uniform", q, r, "all"), "fp_other"), 1) for q in RATES] for r in RULES]) + [""]
    reg = Q.regime()
    R += ["### F1 tầng `all` theo (µt; µw), che 30%, cơ chế `uniform`", ""]
    zs = sorted({reg[n] for n in nets()})
    R += Q.table(["cách"] + ["(%g; %g)" % z for z in zs],
                 [[LABEL[r]] + [Q.f(Q.mean(v for n, v in T.col(("oracle", "uniform", 0.3, r, "all"), "f1").items() if reg[n] == z), 3) for z in zs] for r in RULES]) + [""]
    R += ["## Phủ nền là phủ của thuật toán", "", "Chỉ che các mức thuộc mà thuật toán đã tìm đúng. Mức thêm đúng nhưng không nằm trong tập bị che (thuật toán bỏ sót "
          "từ đầu) không tính vào precision, đếm ở cột riêng.", ""]
    for m in Q.MAIN:
        R += ["### %s, tầng `all`" % m, ""] + prf_table(T, m, "uniform", "all") + [""]
    R += ["### Che 30%: F1 theo tầng, số mức sai ở đỉnh không bị che, số mức đúng ngoài tập che", ""]
    body = []
    for m in Q.MAIN:
        for r in RULES:
            k = lambda st: (m, "uniform", 0.3, r, st)
            body.append([m, LABEL[r]] + [Q.f(T.mean(k(st), "f1"), 3) for st in STRATA] + [Q.f(T.mean(k("all"), c), 1) for c in ("fp_other", "bonus")])
    R += Q.table(["thuật toán", "cách", "F1 unassigned", "F1 overlap", "sai ngoài", "đúng ngoài"], body) + [""]
    R += ["### NR so với từng cách: F1 tầng `all`, BH trên 168 phép", ""]
    res = Q.family({(m, "%d%%" % (100 * q), "NR − " + LABEL[r]): Q.pair(T.col((m, "uniform", q, "NR", "all"), "f1"), T.col((m, "uniform", q, r, "all"), "f1"))
                    for m in Q.MAIN for q in RATES for r in RULES if r != "NR"})
    J["tests"]["detector_all"] = {"|".join(k): v for k, v in res.items()}
    R += Q.test_table(res, ("thuật toán", "che")) + [""]
    R += count_part(T, J)
    (Q.OUT / "G3.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    jobs.write_json(Q.OUT / "g3.json", dict(J, status="ok"))
    print("Đã ghi G3.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("oracle", "detector", "count", "score", "report"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    {"oracle": oracle, "detector": detector, "count": count, "score": score, "report": report}[a.cmd](a)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "one":
        base, net = sys.argv[2:]
        oracle_one(net) if base == "oracle" else count_one(net, base[4:]) if base.startswith("cnt_") else detector_one(net, base)
    else:
        main()
