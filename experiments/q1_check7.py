# Tính lại số chính của gói 7 từ tệp thô bằng mã riêng: ngưỡng, mức thêm, FDP, FAR, ONMI, Wilcoxon, BH. Không dùng q1_gate, q1_ext, q1_common.
#   python3 -m experiments.q1_check7
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from experiments.q1_check import ROOT, onmi

RAW = ROOT / "results" / "q1" / "raw" / "g7"
TAU, ALPHA, FLOOR = 0.04, 0.02, 0.5
METHODS = ("oslom", "clusterone", "infomap", "slpa", "bigclam", "danmf")


# điểm của mỗi đỉnh rút lại là điểm lớn nhất; gộp các phần có cộng đồng; ngưỡng nhỏ nhất >= sàn để số đỉnh đạt không quá floor(α m)
def cut(folds, col):
    pool, m = [], 0
    for f in folds:
        if not f["kept"]:
            continue
        m += f["size"]
        best = {}
        for c in f["cells"]:
            best[c[0]] = max(best.get(c[0], -9.0), c[col])
        pool += best.values()
    if not m:
        return math.inf
    k = math.floor(ALPHA * m + 1e-9)
    for t in [FLOOR] + sorted({z for z in pool if z > FLOOR}):
        if sum(z >= t for z in pool) <= k:
            return t
    return math.nextafter(max(pool), math.inf)


def one(p):
    import settings  # noqa: F401
    from bench import datasets
    r = json.loads(p.read_text())
    d = r["gate"][1] - r["gate"][0] if r["gate"] else 0.0
    out = {"kind": r["kind"], "net": r["net_id"], "method": r["method"]}
    adds = {}
    for name, col in (("NR", 2), ("JOINT", 3)):
        t = cut(r["folds"], col)
        adds[name] = [(c[0], c[1]) for c in r["cells"] if c[col] >= t]
    adds["GATE"] = adds["JOINT"] if d > TAU else adds["NR"]
    if r["kind"] != "net":
        F = set(r["F"])
        return dict(out, **{n: len({u for u, _ in a} & F) / len(F) for n, a in adds.items()})
    truth = [frozenset(c) for c in datasets.load("fresh4", r["net_id"])[1]]
    where = defaultdict(set)
    for i, c in enumerate(truth):
        for u in c:
            where[u].add(i)
    own = [max(range(len(truth)), key=lambda i: len(truth[i].intersection(c))) for c in r["cover"]]
    memo = {}
    for n, a in dict(adds, base=[]).items():
        key = tuple(sorted(a))
        if key not in memo:
            cover = [set(c) for c in r["cover"]]
            for u, j in a:
                cover[j].add(u)
            g = [(u, j) for u, j in a if u in where]
            memo[key] = (sum(own[j] not in where[u] for u, j in g) / len(g) if g else 0.0, onmi([frozenset(c) for c in cover], truth, r["n"]))
        out[n] = memo[key]
    return out


# Wilcoxon hai phía, bỏ hiệu bằng 0, xấp xỉ chuẩn có hiệu chỉnh hạng bằng nhau
def wilcoxon(d):
    d = [x for x in d if x]
    n = len(d)
    if not n:
        return 1.0
    s = sorted(range(n), key=lambda i: abs(d[i]))
    rank, ties, i = [0.0] * n, 0, 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[s[j + 1]]) == abs(d[s[i]]):
            j += 1
        for k in range(i, j + 1):
            rank[s[k]] = (i + j) / 2 + 1
        ties += (j - i + 1) ** 3 - (j - i + 1)
        i = j + 1
    w = sum(r for r, x in zip(rank, d) if x > 0)
    z = (w - n * (n + 1) / 4) / math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - ties / 48)
    return math.erfc(abs(z) / math.sqrt(2))


def main():
    ps = [RAW / k / "fresh4" / m for k in ("net", "null", "pn0.2", "pn0.5") for m in METHODS]
    ps = [p for d in ps for p in sorted(d.glob("*.json"))]
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(one, ps, chunksize=8))
    ref = {(r["kind"], r["net_id"], r["method"], r["rule"]): r for r in csv.DictReader((ROOT / "results" / "q1" / "scores_g7_held.csv").open(encoding="utf-8"))}
    worst = defaultdict(float)
    for x in got:
        for n in ("base", "NR", "GATE", "JOINT"):
            r = ref[x["kind"], x["net"], x["method"], n]
            if x["kind"] == "net":
                worst["fdp"] = max(worst["fdp"], abs(x[n][0] - float(r["fdp"])))
                worst["onmi"] = max(worst["onmi"], abs(x[n][1] - float(r["onmi"])))
            elif n != "base":
                worst["far"] = max(worst["far"], abs(x[n] - float(r["far"])))
    print("tệp:", len(got), "| lệch lớn nhất so với scores_g7_held.csv:", dict(worst))
    high = lambda n: float(n.split("_muw")[1].split("_")[0]) > float(n.split("_mut")[1].split("_")[0])
    ps = []
    for m in METHODS:
        A = [x for x in got if x["kind"] == "net" and x["method"] == m]
        H, L = [x for x in A if high(x["net"])], [x for x in A if not high(x["net"])]
        mean = lambda v: sum(v) / len(v)
        ps.append(wilcoxon([round(x["GATE"][0] - x["NR"][0], 12) for x in H]))
        far = {k: mean([x["GATE"] for x in got if x["kind"] == k and x["method"] == m]) for k in ("null", "pn0.2", "pn0.5")}
        print("%-10s H1 FDP %.4f -> %.4f (%+.4f) p %.2g | H2 ONMI %+.4f, xấu nhất %+.4f (%d mạng) | H3 FAR %s | cổng - gốc, µw > µt: %+.4f" % (
            m, mean([x["NR"][0] for x in H]), mean([x["GATE"][0] for x in H]), mean([x["GATE"][0] - x["NR"][0] for x in H]), ps[-1],
            mean([x["GATE"][1] - x["NR"][1] for x in L]), min(x["GATE"][1] - x["NR"][1] for x in L), len(L),
            " ".join("%.3f" % v for v in far.values()), mean([x["GATE"][1] - x["base"][1] for x in H])))
    s = sorted(range(6), key=lambda i: ps[i])
    q = [0.0] * 6
    run = 1.0
    for r in range(5, -1, -1):
        run = min(run, ps[s[r]] * 6 / (r + 1))
        q[s[r]] = run
    print("p sau BH:", {m: "%.2g" % v for m, v in zip(METHODS, q)})


if __name__ == "__main__":
    main()
