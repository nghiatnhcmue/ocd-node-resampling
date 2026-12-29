# Tính lại số của gói 5 từ tệp thô bằng mã riêng: ngưỡng, mức thêm, ONMI, FDP, FAR, bảng trung bình, Wilcoxon chính xác, BH, bản đồ (µt; µw), EM.
# Không dùng q1_sens, q1_common; q1_ext chỉ được gọi ở phần em, để lấy điểm cần đối chiếu.
#   python3 -m experiments.q1_check5 scores | tests | em
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from experiments.q1_check import E34, RAW, ROOT, load, onmi, rows
from experiments.q1_check7 import cut as cut7

ALPHA = 0.02
METHODS = ("oslom", "clusterone", "infomap", "slpa", "bigclam", "danmf")
WHO = dict(zip(METHODS, ("OSLOM", "ClusterONE", "Infomap", "SLPA", "BigCLAM", "DANMF")))
G5, G2, G7 = RAW / "g5", RAW / "g2", RAW / "g7"
RATIO = {"10%": 10, "20%": 5, "33%": 3, "50%": 2}


# ngưỡng nhỏ nhất >= sàn để số đỉnh đạt không quá floor(α m); bỏ lượt không còn cộng đồng nào
def cut(runs, floor=0.5):
    runs = [r for r in runs if r[1]]
    m = sum(r[0] for r in runs)
    if not m:
        return math.inf
    pool = sorted((v for r in runs for v in r[2]), reverse=True)
    k = math.floor(ALPHA * m + 1e-9)
    if sum(v >= floor for v in pool) <= k:
        return floor
    x = pool[k]  # điểm thứ k + 1: ngưỡng phải lớn hơn hẳn điểm này
    up = [v for v in pool if v > x]
    return max(min(up), floor) if up else math.nextafter(x, math.inf)


def e34(r):
    tops = defaultdict(list)
    for f, v in r["tops"]["raw"]["C"]:
        tops[f].append(v)
    return [(s, r["kept_folds"]["raw"][f], tops[f]) for f, s in enumerate(r["fold_sizes"])]


triple = lambda rs: [(r["size"], r["kept"], r["tops"]) for r in rs]


class Judge:
    def __init__(self, kind, ds, net, cover, F=None):
        from bench import datasets
        self.cover, self.F, self.memo = cover, F, {}
        if kind == "net":
            g, t = datasets.load(ds, net)[:2]
            self.n, self.T = g.number_of_nodes(), [frozenset(c) for c in t]
            self.lab = frozenset().union(*self.T)
            self.own = [max(range(len(self.T)), key=lambda i: len(self.T[i].intersection(c))) for c in cover]

    def __call__(self, adds):
        a = tuple(sorted(map(tuple, adds)))
        if a not in self.memo:
            if self.F is not None:
                self.memo[a] = (len(a), len({u for u, _ in a} & self.F) / len(self.F))
            else:
                c = [set(x) for x in self.cover]
                for u, j in a:
                    c[j].add(u)
                g = [(u, j) for u, j in a if u in self.lab]
                self.memo[a] = (len(a), len(g), sum(u not in self.T[self.own[j]] for u, j in g), onmi([frozenset(x) for x in c], self.T, self.n))
        return self.memo[a]


def judge(job):
    import settings  # noqa: F401
    kind, net, m = job
    ref = load(E34 / kind / "fresh3" / m / (net + ".json"))
    F = None
    if kind != "net":
        from experiments import explore_final as FN
        F = set(FN.graph_of(kind, "fresh3", net)[2])
    J = Judge(kind, "fresh3", net, ref["cover"], F)
    at = lambda t: [(u, j) for u, j, v in ref["cells"]["raw"] if v >= t]
    out = {}
    g2 = load(G2 / kind / m / (net + ".json"))
    for s in range(3):
        r = load(G5 / "ratio" / kind / m / ("%s_p%d.json" % (net, s)))
        if r is None:
            continue
        for name, K in RATIO.items():
            if K == 5:
                runs = e34(ref) if s == 0 else triple(g2["folds"][5 * (s - 1):5 * s])
                assert len(runs) == 5
            else:
                runs = triple(r["runs"][str(K)])
            for proto, L in (("phủ hết", K), ("5 lượt", 5)):
                t = cut(runs[:L])
                out["ratio", kind, net, m, str(s), proto, name] = (t, sum(not x[1] for x in runs[:L])) + J(at(t))
    for f in (0.3, 0.5, 0.7, 1.0, 1.3):
        t = cut(e34(ref), f)
        out["floor", kind, net, m, f] = (t, t == f) + J(at(t))
    r = load(G5 / "em" / kind / m / (net + "_p0.json"))
    if r:
        for k, a in r["adds"].items():
            out["em", kind, net, m, k] = (r["thresholds"][k], None) + J(a)
        # biến thể gốc: ngưỡng và danh sách thêm phải trùng bản tính từ E34
        t = cut(e34(ref))
        out["same", kind, net, m] = (abs(min(t, 99) - min(r["thresholds"]["C"] or math.inf, 99)), sorted(map(tuple, r["adds"]["C"])) == sorted(at(t)))
    return out


def scores():
    from bench import datasets
    import settings  # noqa: F401
    names = [d["net_id"] for d in datasets.list_networks("fresh3")]
    kinds = {k: [n for n in names if (E34 / k / "fresh3" / "slpa" / (n + ".json")).is_file()] for k in ("net", "null", "pn0.2", "pn0.5")}
    js = [(k, n, m) for k, v in kinds.items() for n in v for m in METHODS]
    got = {}
    with ProcessPoolExecutor(3) as pool:
        for x in pool.map(judge, js, chunksize=4):
            got.update(x)
    worst, count = defaultdict(float), defaultdict(int)
    num = lambda s: math.inf if s in ("", "None", "inf") else float(s)
    for part, key in (("ratio", lambda r: (r["seed"], r["proto"], r["ratio"])), ("floor", lambda r: (float(r["floor"]),)), ("em", lambda r: (r["variant"],))):
        for r in rows("scores_g5_%s.csv" % part):
            v = got.pop((part, r["kind"], r["net_id"], r["method"], *key(r)))
            bad = lambda n, d: worst.__setitem__((part, n), max(worst[part, n], d))
            t = math.inf if v[0] is None else v[0]
            bad("ngưỡng", abs(t - num(r["threshold"])) if math.isfinite(t) or math.isfinite(num(r["threshold"])) else 0.0)
            if part == "ratio":
                bad("lượt rỗng", abs(v[1] - int(r["empty"])))
            bad("số mức", abs(v[2] - int(r["added"])))
            if r["kind"] == "net":
                bad("chấm, sai", abs(v[3] - int(r["graded"])) + abs(v[4] - int(r["false_adds"])))
                bad("onmi", abs(v[5] - float(r["onmi"])))
            else:
                bad("far", abs(v[3] - float(r["far"])))
            count[part, r["kind"]] += 1
    same = [v for k, v in got.items() if k[0] == "same"]
    left = [k for k in got if k[0] != "same"]
    print("dòng đã so:", dict(count), "| còn thừa:", len(left))
    print("lệch lớn nhất:", {" ".join(k): float("%.2g" % v) for k, v in worst.items()})
    print("NR gốc trong phần EM: %d tệp, ngưỡng lệch tối đa %.2g, danh sách thêm trùng %d" % (len(same), max(v[0] for v in same), sum(v[1] for v in same)))


# Wilcoxon hai phía chính xác, bỏ hiệu bằng 0, hạng trung bình khi bằng nhau: đếm mọi cách gán dấu bằng quy hoạch động trên hạng nhân đôi
def exact(d):
    d = [round(x, 12) for x in d if abs(x) > 1e-12]
    n = len(d)
    if not n:
        return 1.0
    s = sorted(d, key=abs)
    rank, i = [], 0
    while i < n:
        j = i
        while j + 1 < n and abs(s[j + 1]) == abs(s[i]):
            j += 1
        rank += [i + j + 2] * (j - i + 1)
        i = j + 1
    tot = sum(rank)
    ways = [0] * (tot + 1)
    ways[0] = 1
    for r in rank:
        for w in range(tot, r - 1, -1):
            ways[w] += ways[w - r]
    w = sum(r for r, x in zip(rank, s) if x > 0)
    return min(1.0, 2 * min(sum(ways[:w + 1]), sum(ways[w:])) / 2 ** n)


def bh(p):
    ks = sorted(p, key=p.get)
    q, run = {}, 1.0
    for r in range(len(ks), 0, -1):
        run = min(run, p[ks[r - 1]] * len(ks) / r)
        q[ks[r - 1]] = run
    return q


mean = lambda v: sum(v) / len(v)


def tests():
    J = json.loads((ROOT / "results" / "q1" / "g5.json").read_text())
    worst = defaultdict(float)
    flips = []

    def family(name, A):
        P = {k: exact([a[n] - b[n] for n in a]) for k, (a, b) in A.items()}
        q = bh(P)
        for k, (a, b) in A.items():
            j = J["tests"][name]["|".join(k)]
            d = mean([a[n] - b[n] for n in a])
            z = ({"mean", "diff", "delta", "d"} & set(j)).pop()
            worst["hiệu " + name] = max(worst["hiệu " + name], abs(d - j[z]))
            verdict = "không khác" if q[k] >= 0.05 else "hơn" if d > 0 else "kém"
            qj = j.get("p_bh", j.get("q"))
            old = "không khác" if qj >= 0.05 else "hơn" if j[z] > 0 else "kém"
            if verdict != old:
                flips.append("%s | %s: %s (q %.3g) -> %s (q %.3g)" % (name, "|".join(k), old, qj, verdict, q[k]))
        print("%s: %d phép, kết luận khác 'không khác' khi tính chính xác: %d" % (name, len(P), sum(v < 0.05 for v in q.values())))

    R = rows("scores_g5_ratio.csv")
    for proto in ("phủ hết", "5 lượt"):
        by = defaultdict(lambda: defaultdict(list))
        for r in R:
            if r["proto"] == proto:
                by[r["kind"], r["method"], r["ratio"]][r["net_id"]].append(r)
        for m in METHODS:
            for x in RATIO:
                a, f = by["net", m, x], by["pn0.2", m, x]
                assert len(a) == 25 and len(f) == 25 and all(len(v) == 3 for v in [*a.values(), *f.values()])
                flat = [r for v in a.values() for r in v]
                sd = lambda v: math.sqrt(sum((y - mean(v)) ** 2 for y in v) / 2)
                on = [[float(r["onmi"]) for r in v] for v in a.values()]
                fa = [mean([float(r["far"]) for r in v]) for v in f.values()]
                mine = {"onmi": mean([mean(v) for v in on]), "sd": mean([sd(v) for v in on]), "fdp": sum(int(r["false_adds"]) for r in flat) / sum(int(r["graded"]) for r in flat),
                        "added": mean([int(r["added"]) for r in flat]), "far": mean(fa), "far_max": max(fa), "empty": sum(int(r["empty"]) for r in flat) / sum(int(r["runs"]) for r in flat)}
                for k, v in mine.items():
                    worst["bảng tỉ lệ"] = max(worst["bảng tỉ lệ"], abs(v - J["ratio"]["%s|%s|%s" % (proto, m, x)][k]))
        o = lambda m, x: {n: mean([float(r["onmi"]) for r in v]) for n, v in by["net", m, x].items()}
        family("ratio " + proto, {(WHO[m], x + " − 20%"): (o(m, x), o(m, "20%")) for m in METHODS for x in RATIO if x != "20%"})
    R = rows("scores_g5_floor.csv")
    o = lambda m, f: {r["net_id"]: float(r["onmi"]) for r in R if r["kind"] == "net" and r["method"] == m and float(r["floor"]) == f}
    family("floor", {(WHO[m], "t₀ = %g − 0,5" % f): (o(m, f), o(m, 0.5)) for m in METHODS for f in (0.3, 0.7, 1.0, 1.3)})
    R = rows("scores_g5_em.csv")
    names = {"E5": "5 bước", "E20": "20 bước", "E200": "200 bước", "STR": "khởi tạo theo strength", "NOBG": "không thành phần nền", "BH_ONLY": "bỏ tỉ phần"}
    o = lambda m, k: {r["net_id"]: float(r["onmi"]) for r in R if r["kind"] == "net" and r["method"] == m and r["variant"] == k}
    family("em", {(WHO[m], v + " − NR"): (o(m, k), o(m, "C")) for m in METHODS for k, v in names.items()})
    grid(J["map"], worst)
    print("lệch lớn nhất:", {k: float("%.2g" % v) for k, v in worst.items()})
    print("kết luận đổi khi dùng p chính xác:", len(flips), *flips, sep="\n  ")


# bản đồ (µt; µw) từ tệp thô của gói 7
def cell(p):
    import settings  # noqa: F401
    r = json.loads(p.read_text())
    J = Judge("net", "grid4", r["net_id"], r["cover"])
    t = cut7(r["folds"], 2)
    a, b = J([(c[0], c[1]) for c in r["cells"] if c[2] >= t]), J([])
    part = r["net_id"].split("_mut")[1].split("_")
    return r["method"], float(part[0]), float(part[1][3:]), a[3] - b[3], a[1], a[2]


def grid(M, worst):
    ps = [p for m in METHODS for p in sorted((G7 / "net" / "grid4" / m).glob("*.json"))]
    by = defaultdict(list)
    with ProcessPoolExecutor(3) as pool:
        for x in pool.map(cell, ps, chunksize=8):
            by[x[:3]].append(x[3:])
    assert len(ps) == 450 and len(by) == 150 and all(len(v) == 3 for v in by.values())
    for (m, t, w), v in by.items():
        j = M["%s|%g|%g" % (m, t, w)]
        g = sum(x[1] for x in v)
        worst["bản đồ hiệu"] = max(worst["bản đồ hiệu"], abs(mean([x[0] for x in v]) - j["gain"]))
        worst["bản đồ fdp"] = max(worst["bản đồ fdp"], abs(sum(x[2] for x in v) / g - j["fdp"]) if g else float(j["fdp"] is not None))
    print("bản đồ: 450 tệp, 150 ô")


# EM viết lại từ công thức, từng đỉnh một, không dùng ma trận; so với điểm của q1_ext trên vài mạng
def em():
    import settings as S
    import numpy as np
    from bench import datasets
    from experiments import q1_ext as X
    S.preload_native_libs()
    V = {"C": (60, 0, 1), "EM:E5": (5, 0, 1), "EM:E20": (20, 0, 1), "EM:E200": (200, 0, 1), "EM:STR": (60, 1, 1), "EM:NOBG": (60, 0, 0)}
    names = [d["net_id"] for d in datasets.list_networks("fresh3") if "_on0_" not in d["net_id"]]
    worst, count = defaultdict(float), 0
    for net, m in zip((names[3], names[40], names[77]), ("slpa", "clusterone", "bigclam")):
        g = datasets.load("fresh3", net)[0]
        cover = [set(c) for c in load(E34 / "net" / "fresh3" / m / (net + ".json"))["cover"]]
        nodes = sorted(g)
        rows_ = np.zeros(len(nodes), dtype=bool)
        rows_[::9] = True
        sc = X.score(g, cover, rows_, tuple(V) + ("BH_ONLY",))
        deg = {u: sum(1 for v in g[u] if v != u) for u in g}
        two = sum(deg.values())
        for i in np.nonzero(rows_)[0]:
            u = nodes[i]
            nb = [(v, g[u][v]["weight"]) for v in g[u] if v != u]
            if not nb:
                continue
            near = [a for a, j in enumerate(sc["keep"]) if u in cover[j] or any(v in cover[j] for v, _ in nb)]
            tot = sum(w for _, w in nb)
            dens = {(v, a): deg[v] / max(sum(deg[x] for x in cover[sc["keep"][a]] if x != u), 1e-9) if v in cover[sc["keep"][a]] else 0.0 for v, _ in nb for a in near}
            for key, (steps, strong, bg) in V.items():
                use = [(v, w) for v, w in nb if bg or any(dens[v, a] for a in near)]
                comp = (["nền"] if bg else []) + near
                pi = {a: 1.0 / len(comp) for a in comp}
                if strong:
                    s = {a: sum(w for v, w in nb if v in cover[sc["keep"][a]]) for a in near}
                    if sum(s.values()):
                        pi.update({a: s[a] / sum(s.values()) * len(near) / len(comp) for a in near})
                all_w = sum(w for _, w in use)
                for _ in range(steps):
                    new = dict.fromkeys(comp, 0.0)
                    for v, w in use:
                        z = {a: pi[a] * (deg[v] / two if a == "nền" else dens[v, a]) for a in comp}
                        q = sum(z.values())
                        for a in comp:
                            new[a] += w * z[a] / q / all_w
                    pi = new
                top = max(pi[a] for a in near)
                for a in near:
                    if u not in cover[sc["keep"][a]]:
                        worst[key] = max(worst[key], abs(sc["BH_ONLY"][i, a] * pi[a] / max(top, 1e-12) - sc[key][i, a]))
                        count += 1
    print("EM: %d ô đã so, lệch lớn nhất của điểm:" % count, {k: float("%.2g" % v) for k, v in worst.items()})


if __name__ == "__main__":
    {"scores": scores, "tests": tests, "em": em}[sys.argv[1]]()
