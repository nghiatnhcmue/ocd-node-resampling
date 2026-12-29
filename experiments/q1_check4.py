# Tính lại số chính của gói 4 từ tệp thô bằng mã riêng: ONMI, FDP phần thêm (CYC2008), FAR trên đỉnh null.
#   python3 -m experiments.q1_check4
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np

from experiments.q1_check import ROOT, onmi

RAW = ROOT / "results" / "q1" / "raw" / "g4"
METHODS = ("oslom", "clusterone", "infomap", "slpa", "bigclam", "danmf")


def main():
    from experiments import q1_ppi as G4, q2_supplement as Q2  # chỉ lấy nhãn, đồ thị và seed của null một phần
    ref = {(r["net_id"], r["method"], r["rule"]): r for r in csv.DictReader((ROOT / "results" / "q1" / "scores_g4.csv").open(encoding="utf-8")) if r["gold"] == "cyc2008"}
    worst, count, pool = defaultdict(float), defaultdict(int), defaultdict(lambda: [0, 0])
    mean = defaultdict(list)
    for net in G4.nets():
        T = [frozenset(c) for c in Q2.golds(G4.DS, net)["cyc2008"]]
        lab = frozenset().union(*T)
        for m in METHODS:
            r = json.loads((RAW / "net" / m / ("%s_r0.json" % net)).read_text())
            for rule in ("base", "NR", "FT13", "FN", "NR_JOINT"):
                add = r["adds"].get(rule, [])
                cover = [set(c) for c in r["cover"]]
                own = [max(range(len(T)), key=lambda i: len(T[i] & c)) for c in map(frozenset, cover)]
                for u, j in add:
                    cover[j].add(u)
                v = onmi([c for c in (frozenset(c & lab) for c in cover) if len(c) >= 2], T, len(lab))
                x = ref[net, m, rule]
                worst["onmi"] = max(worst["onmi"], abs(v - float(x["onmi"])))
                g = [(u, j) for u, j in add if u in lab]
                w = sum(u not in T[own[j]] for u, j in g)
                worst["số mức chấm và sai"] = max(worst["số mức chấm và sai"], abs(len(g) - int(x["graded"])) + abs(w - int(x["false_adds"])))
                pool[m, rule][0] += w
                pool[m, rule][1] += len(g)
                mean[m, rule].append(v)
                count["net"] += 1
    far = defaultdict(list)
    for kind in ("null", "pn0.2"):
        for m in METHODS:
            for p in sorted((RAW / kind / m).glob("*.json")):
                r = json.loads(p.read_text())
                n = r["n"]
                # null toàn phần: mọi đỉnh; null 20%: đúng tập đỉnh rút theo seed đã ghi
                key = (kind, r["net_id"], r["rep"])
                if key not in FS:
                    FS[key] = set(range(n)) if kind == "null" else set(Q2.ppi_graph(kind, G4.DS, r["net_id"], r["rep"])[2])
                F = FS[key]
                for rule in ("NR", "FT13", "FN", "NR_JOINT"):
                    v = len({u for u, _ in r["adds"][rule]} & F) / len(F)
                    worst["far"] = max(worst["far"], abs(v - r["rates"][rule]))
                    far[kind, m, rule].append(v)
                    count[kind] += 1
    dot(G4, Q2, ref, worst, count)
    print("so sánh:", dict(count), "| lệch lớn nhất:", {k: float("%.3g" % v) for k, v in worst.items()})
    f = lambda v: "%.3f" % np.mean(v)
    for m in METHODS:
        print("%-10s ONMI gốc %s NR %s FT-1.3 %s FN %s | FDP NR %.2f FT-1.3 %.2f FN %.2f | FAR null NR %s FN %s, 20%% NR %s FT %s FN %s" % (
            m, *(f(mean[m, r]) for r in ("base", "NR", "FT13", "FN")), *(pool[m, r][0] / max(pool[m, r][1], 1) for r in ("NR", "FT13", "FN")),
            f(far["null", m, "NR"]), f(far["null", m, "FN"]), f(far["pn0.2", m, "NR"]), f(far["pn0.2", m, "FT13"]), f(far["pn0.2", m, "FN"])))


# DOT-CCM: dựng lại bốn phủ từ Pha I và hai danh sách thêm, rồi tính ONMI, FDP bước cuối, FAR và tỉ lệ đỉnh null thuộc từ 2 cộng đồng
def four(r):
    def plus(cover, adds):
        out = [set(c) for c in cover]
        for u, j in adds:
            out[j].add(u)
        return out
    p1 = [set(c) for c in r["cover"]]
    full = plus(p1, r["phase2_adds"])
    return {"P1": (p1, p1, []), "FULL": (full, p1, r["phase2_adds"]), "P1_NR": (plus(p1, r["nr_adds"]["P1"]), p1, r["nr_adds"]["P1"]),
            "FULL_NR": (plus(full, r["nr_adds"]["FULL"]), full, r["nr_adds"]["FULL"])}


def times(cover, n):
    k = np.zeros(n, dtype=int)
    for c in cover:
        k[list(c)] += 1
    return k


def dot(G4, Q2, ref, worst, count):
    for p in sorted((RAW / "net" / "dotccm").glob("*.json")):
        r = json.loads(p.read_text())
        T = [frozenset(c) for c in Q2.golds(G4.DS, r["net_id"])["cyc2008"]]
        lab = frozenset().union(*T)
        for rule, (cover, start, add) in four(r).items():
            x = ref[r["net_id"], "dotccm", rule]
            v = onmi([c for c in (frozenset(c & lab) for c in cover) if len(c) >= 2], T, len(lab))
            own = [max(range(len(T)), key=lambda i: len(T[i] & c)) for c in start]
            g = [(u, j) for u, j in add if u in lab]
            worst["dot onmi"] = max(worst["dot onmi"], abs(v - float(x["onmi"])))
            worst["dot số mức"] = max(worst["dot số mức"], abs(len(add) - float(x["added"])) + abs(len(g) - int(x["graded"])) + abs(sum(u not in T[own[j]] for u, j in g) - int(x["false_adds"])))
            count["dot net"] += 1
    for kind in ("null", "pn0.2"):
        for p in sorted((RAW / kind / "dotccm").glob("*.json")):
            r = json.loads(p.read_text())
            n = r["n"]
            F = np.arange(n) if kind == "null" else np.array(sorted(Q2.ppi_graph(kind, G4.DS, r["net_id"], r["rep"])[2]))
            k0 = times(r["cover"], n)
            for rule, (cover, _, _) in four(r).items():
                k = times(cover, n)
                worst["dot far"] = max(worst["dot far"], abs((k > k0)[F].mean() - r["rates"][rule]["add"]), abs((k >= 2)[F].mean() - r["rates"][rule]["multi"]))
                count["dot " + kind] += 1


FS = {}
if __name__ == "__main__":
    main()
