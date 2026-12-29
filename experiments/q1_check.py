# Tính lại số chính của gói 1 đến 3 từ tệp thô bằng mã riêng (không dùng hàm của q1_*), rồi so với bảng điểm.
#   python3 -m experiments.q1_check g1|g2|g3
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "q1" / "raw"
E34 = ROOT / "results" / "explore" / "final" / "raw"


def load(p):
    p = Path(p)
    if not p.is_file():
        return None
    x = json.loads(p.read_text())
    return x if x.get("status") == "ok" else None


def rows(name):
    with (ROOT / "results" / "q1" / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def truth_of(net):
    import settings  # noqa: F401
    from bench import datasets
    return [frozenset(c) for c in datasets.load("fresh3", net)[1]]


# ONMI của McDaid, Greene, Hurley (chuẩn hóa max), viết lại từ định nghĩa
def onmi(X, Y, n):
    h = lambda w: -(w / n) * math.log2(w / n) if w > 0 else 0.0
    ent = lambda c: h(len(c)) + h(n - len(c))

    def cond(A, B):
        tot = 0.0
        for a in A:
            best = ent(a)
            for b in B:
                k = len(a & b)
                d, c, b_ = k, len(a) - k, len(b) - k
                z = n - d - c - b_
                if h(z) + h(d) >= h(b_) + h(c):
                    best = min(best, h(z) + h(d) + h(b_) + h(c) - ent(b))
            tot += best
        return tot
    X, Y = [c for c in X if c], [c for c in Y if c]
    hx, hy = sum(map(ent, X)), sum(map(ent, Y))
    if max(hx, hy) == 0:
        return float(set(X) == set(Y))
    return 0.5 * (hx - cond(X, Y) + hy - cond(Y, X)) / max(hx, hy)


# ngưỡng theo thứ hạng: số điểm >= t không quá k = floor(alpha * total)
def kth(tops, total, alpha, floor=0.5):
    if not total:
        return math.inf
    k = math.floor(alpha * total + 1e-9)
    xs = sorted((v for v in tops if v >= floor), reverse=True)
    if len(xs) <= k:
        return floor
    bar = xs[k]
    up = [v for v in xs[:k] if v > bar]
    return min(up) if up else math.inf


def thr(runs, alpha, drop):
    use = [r for r in runs if r["kept"] or not drop]
    return kth([v for r in use for v in r["tops"]], sum(r["size"] for r in use), alpha)


def wrong(truth, base, adds):
    best = [max(range(len(truth)), key=lambda i: len(truth[i] & c)) if c else None for c in base]
    return sum(1 for u, j in adds if best[j] is None or u not in truth[best[j]])


def plus(cover, adds):
    out = [set(c) for c in cover]
    for u, j in adds:
        out[j].add(u)
    return [frozenset(c) for c in out]


def same(a, b, tol=1e-6):
    if a is None or b is None or math.isinf(a) or math.isinf(b):
        return (a is None or math.isinf(a)) and (b is None or math.isinf(b))
    return abs(a - b) <= tol


def value(x):
    return None if x in ("", "None") else float(x)


class Tally:
    def __init__(self):
        self.n, self.bad = defaultdict(int), defaultdict(list)

    def add(self, what, ok, where):
        self.n[what] += 1
        if not ok:
            self.bad[what].append(where)

    def show(self):
        for k in self.n:
            print("%-28s %d phép, %d lệch %s" % (k, self.n[k], len(self.bad[k]), self.bad[k][:3] or ""))
        if any(self.bad.values()):
            raise SystemExit(1)


def g1():
    T = Tally()
    tab = {(r["net_id"], r["config"]): r for r in rows("scores_g1.csv")}
    mean = defaultdict(list)
    for net in sorted({n for n, _ in tab}):
        r, tr = load(RAW / "g1" / "net" / (net + ".json")), truth_of(net)
        for b in ("P1", "FULL"):
            t = thr(r["runs"][b], r["alpha"], True)
            T.add("ngưỡng NR", same(t, r["threshold"][b]), (net, b))
            mine = {(u, j) for u, j, v in r["cells"][b] if v >= t}
            T.add("tập thêm của NR", mine == {tuple(x) for x in r["nr_adds"][b]}, (net, b))
        p1 = [frozenset(c) for c in r["cover"]]
        full = plus(p1, r["phase2_adds"])
        for c, base, adds in (("P1", p1, []), ("FULL", p1, r["phase2_adds"]), ("P1_NR", p1, r["nr_adds"]["P1"]), ("FULL_NR", full, r["nr_adds"]["FULL"])):
            v = onmi(plus(base, adds), tr, r["n"])
            mean[c].append(v)
            T.add("ONMI", same(v, float(tab[net, c]["onmi"]), 1e-9), (net, c))
            T.add("số thêm sai", wrong(tr, base, adds) == int(tab[net, c]["false_adds"]), (net, c))
    print({c: round(sum(v) / len(v), 4) for c, v in mean.items()})
    T.show()


# 5 phần của E34, dạng lượt chạy
def e34_folds(ref):
    return [{"size": s, "kept": ref["kept_folds"]["raw"][f], "tops": [v for g, v in ref["tops"]["raw"]["C"] if g == f]} for f, s in enumerate(ref["fold_sizes"])]


def g2():
    T = Tally()
    tab = rows("scores_g2.csv") + rows("rates_g2.csv")
    by = defaultdict(list)
    for r in tab:
        by[r["kind"], r["net_id"], r["method"]].append(r)
    truths = {}
    for (kind, net, m), rs in sorted(by.items()):
        rec, ref = load(RAW / "g2" / kind / m / (net + ".json")), load(E34 / kind / "fresh3" / m / (net + ".json"))
        runs = {"FN": rec["full"], "NR": e34_folds(ref) + rec["folds"]}
        T.add("đủ lượt", len(rec["full"]) == 20 and len(rec["folds"]) == 15, (kind, net, m))
        for r in rs:
            t = 1.3010299956639813 if r["rule"] == "FT" else thr(runs[r["rule"]][:int(r["B"])], float(r["alpha"]), r["policy"] == "drop")
            T.add("ngưỡng", same(t, value(r["threshold"])), (kind, net, m, r["rule"], r["alpha"], r["B"], r["policy"]))
            adds = [(u, j) for u, j, v in ref["cells"]["raw"] if v >= t]
            if kind != "net":
                F = set(ref["F"]) if ref.get("F") else None
                if F:
                    T.add("FAR", same(len({u for u, _ in adds if u in F}) / len(F), float(r["far"]), 1e-12), (kind, net, m))
                continue
            T.add("số thêm", len(adds) == int(r["added"]), (net, m, r["rule"]))
            if (r["alpha"], r["B"]) in (("0.02", "5"), ("0.0", "0")):
                tr = truths.setdefault(net, truth_of(net))
                T.add("số thêm sai", wrong(tr, [frozenset(c) for c in ref["cover"]], adds) == int(r["false_adds"]), (net, m, r["rule"]))
                if net.endswith(("seed1", "seed2")) and r["policy"] in ("drop", "-"):
                    T.add("ONMI", same(onmi(plus(ref["cover"], adds), tr, ref["n"]), float(r["onmi"]), 1e-9), (net, m, r["rule"]))
    T.show()


# phần bổ sung `count`: ngưỡng, cùng số mức bị che, và ngưỡng thấp hơn thì số thêm đúng lẫn sai không được giảm
def count_part(T, m, name, rec):
    ref, new, det = load(E34 / "net" / "fresh3" / m / name), load(RAW / "g2" / "net" / m / name), load(RAW / "g3" / ("det_" + m) / name)
    t = {"FN": thr(new["full"][:5], 0.02, False), "NR": thr(e34_folds(ref), 0.02, False)}
    T.add("count: đủ trường hợp", len(rec["cases"]) == len(det["cases"]), (m, name))
    for k in t:
        T.add("count: ngưỡng", same(t[k], rec["thresholds"][k]), (m, name, k))
        for a, b in zip(rec["cases"], det["cases"]):
            x, y, old = a["grade"][k], b["grade"][k], b["thresholds"][k]
            T.add("count: cùng mức bị che", x["hidden"] == y["hidden"], (m, name))
            if t[k] <= (math.inf if old is None else old):
                T.add("count: đơn điệu", all(x[c][s] >= y[c][s] for c in ("tp", "fp") for s in x[c]), (m, name, k))


def g3():
    T = Tally()
    tab = {}
    for r in rows("scores_g3.csv"):
        if r["rule"] in ("NR", "FN", "FT"):
            tab[r["base"], r["net_id"], r["mech"], float(r["rate"]), int(r["seed"]), r["rule"], r["stratum"]] = r
    for d in sorted((RAW / "g3").iterdir()):
        for p in sorted(d.glob("*.json")):
            rec = load(p)
            if not rec:
                T.add("đủ việc", False, str(p))
                continue
            if d.name.startswith("cnt_"):
                count_part(T, d.name[4:], p.name, rec)
                continue
            tr = truth_of(rec["net_id"])
            cnt = defaultdict(int)
            for c in tr:
                for u in c:
                    cnt[u] += 1
            orac = rec["base"] == "oracle"
            full = tr if orac else [frozenset(c) for c in load(E34 / "net" / "fresh3" / rec["base"] / p.name)["cover"]]
            best = list(range(len(tr))) if orac else [max(range(len(tr)), key=lambda i: len(tr[i] & c)) if c else None for c in full]
            good = lambda u, j: best[j] is not None and u in tr[best[j]]
            for c in rec["cases"]:
                hid = {tuple(x) for x in c["hidden"]}
                key = (rec["base"], rec["net_id"], c["mech"], float(c["rate"]), int(c["seed"]))
                T.add("tập che hợp lệ", all(cnt[u] >= 2 and u in full[j] and good(u, j) for u, j in hid), key)
                left = defaultdict(int)
                for j, x in enumerate(full):
                    for u in x:
                        left[u] += (u, j) not in hid
                touched = {u for u, _ in hid}
                for rule in ("NR", "FN", "FT"):
                    adds = {tuple(x) for x in c["adds"][rule]}
                    T.add("không thêm mức đã có", not any(u in full[j] and (u, j) not in hid for u, j in adds), key + (rule,))
                    for st, on in (("all", lambda u: True), ("unassigned", lambda u: u in touched and not left[u]), ("overlap", lambda u: u in touched and left[u] > 0)):
                        H = {x for x in hid if on(x[0])}
                        if not H:
                            continue
                        A = {x for x in adds if on(x[0]) and (x in hid or not good(*x))}
                        f1 = 2 * len(A & H) / (len(A) + len(H))
                        r = tab[key + (rule, st)]
                        T.add("F1", same(f1, float(r["f1"]), 1e-12), key + (rule, st))
                        T.add("recall", same(len(A & H) / len(H), float(r["recall"]), 1e-12), key + (rule, st))
    T.show()


if __name__ == "__main__":
    {"g1": g1, "g2": g2, "g3": g3}[sys.argv[1]]()
