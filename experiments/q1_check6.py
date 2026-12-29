# Đối chứng gói 6. far: chạy lại một số việc FAR bằng bộ chấm gốc của bài (explore_post.all_scores), dòng số ngẫu nhiên và mã ngưỡng viết lại ở đây.
#   python3 -m experiments.q1_check6 far | time
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

from experiments.q1_check import RAW

JOBS = [("pn0.2", "scale10", "_n10000_mut0.3_muw0.3_on1000_om2_seed2", "infomap"), ("pn0.2", "fresh5", "_n5000_mut0.3_muw0.3_on500_om2_seed1", "slpa"),
        ("null", "fresh5", "_n5000_mut0.3_muw0.3_on0_omx_seed2", "slpa"), ("pn0.5", "fresh5", "_n5000_mut0.3_muw0.3_on500_om2_seed2", "clusterone"),
        ("pn0.2", "fresh5", "_n5000_mut0.3_muw0.3_on0_omx_seed3", "infomap")]


# (điểm lớn nhất của các đỉnh được xét, số đỉnh) mỗi lượt -> ngưỡng nhỏ nhất >= 0,5 để không quá floor(a·m) đỉnh đạt
def cut(runs, a):
    m = sum(n for _, n in runs)
    if not m:
        return math.inf
    pool = sorted((x for v, _ in runs for x in v), reverse=True)
    k = math.floor(a * m + 1e-9)
    if sum(x >= 0.5 for x in pool) <= k:
        return 0.5
    up = [x for x in pool if x > pool[k]]
    return max(0.5, min(up)) if up else math.nextafter(pool[k], math.inf)


def far_one(job):
    import settings as S
    import numpy as np
    from experiments import explore_calib as CAL, explore_final as FN, explore_fold as FO, explore_post as P
    import methods
    S.preload_native_libs()
    kind, ds, tail, m = job
    net = "lfrw" + tail
    old = json.loads((RAW / "g6" / "far" / kind / ds / m / (net + ".json")).read_text())
    g, _, F = FN.graph_of(kind, ds, net)
    run = lambda h: [set(map(int, c)) for c in methods.load(m).run(h)[0] if c]
    tops = lambda sc, mask: ([float(x) for x in sc["C"].max(1)[mask] if x > 0], int(mask.sum())) if sc else ([], 0)
    base = P.all_scores(g, run(g))
    rng = np.random.default_rng(51000)
    part = rng.permutation(len(g)) % 5
    folds = []
    for f in range(5):
        h = FO.redraw(g, part == f, rng)
        folds.append(tops(P.all_scores(h, run(h)), part == f))
    th = {"NR": cut(folds, 0.02), "FT13": -math.log10(0.05), "FT05": 0.5}
    if "FN" in old["rates"]:
        every = np.ones(len(g), dtype=bool)
        full = [tops(P.all_scores(h, run(h)), every) for h in (CAL.null_of(g, s) for s in (31001, 31002))]
        th["FN"] = cut([(v, len(g)) for v, _ in full], 0.025)
    top = base["C"].max(1) if base else np.full(len(g), -np.inf)
    hit = lambda t: sum(top[i] >= t for i, u in enumerate(base["nodes"]) if u in F) / len(F)
    d = {k: abs(hit(t) - old["rates"][k]) for k, t in th.items()}
    e = {k: abs(t - (math.inf if old["thresholds"][k] is None else old["thresholds"][k])) if math.isfinite(t) else float(old["thresholds"][k] is not None) for k, t in th.items()}
    print(kind, ds, net, m, "| lệch FAR:", {k: float("%.2g" % v) for k, v in d.items()}, "| lệch ngưỡng:", {k: float("%.2g" % v) for k, v in e.items()}, flush=True)


# time: tính lại trung vị, tỉ số, tăng tốc của hai bảng thời gian, và ONMI, FDP ở ba cỡ mạng, từ tệp thô
def quality(key):
    import settings  # noqa: F401
    from bench import datasets
    from experiments.q1_check import onmi
    ds, m, net = key
    p = RAW / "g6" / "time" / "fast" / "seq" / ds / m / (net + ".json")
    r = json.loads(p.read_text())
    g, t = datasets.load(ds, net)[:2]
    T = [frozenset(c) for c in t]
    lab = frozenset().union(*T)
    own = [max(range(len(T)), key=lambda i: len(T[i].intersection(c))) for c in r["cover"]]
    out = {}
    for name, add in (("base", []), ("NR", r["adds"]), ("FT13", r["ft13"])):
        c = [set(x) for x in r["cover"]]
        for u, j in add:
            c[j].add(u)
        q = [(u, j) for u, j in add if u in lab]
        out[name] = (onmi([frozenset(x) for x in c], T, g.number_of_nodes()), len(add), len(q), sum(u not in T[own[j]] for u, j in q))
    return key, out


def time_check():
    from collections import defaultdict
    from statistics import median
    from experiments.q1_check import ROOT, rows
    G = json.loads((ROOT / "results" / "q1" / "g6.json").read_text())
    idle, run = {}, defaultdict(dict)
    for p in (ROOT / "results" / "explore" / "final" / "timing_idle").rglob("*.json"):
        r = json.loads(p.read_text())
        if r.get("status") == "ok" and "total_par_s" in r:
            idle[r["dataset"], r["method"], r["net_id"]] = r
    for p in (RAW / "g6" / "time").rglob("*.json"):
        r = json.loads(p.read_text())
        if r["status"] == "ok":
            run[r["impl"], r["mode"], r["dataset"], r["method"]][r["net_id"]] = r
    worst, warm = defaultdict(float), defaultdict(list)
    bad = lambda k, d: worst.__setitem__(k, max(worst[k], d))
    for (impl, mode, ds, m), R in run.items():
        if (impl, mode) == ("paper", "par5"):
            j = G["paper"][ds + "|" + m]
            I = {n: idle[ds, m, n] for n in R}
            bad("bảng ước tính", max(abs(median(r["total"] for r in R.values()) - j["real"]), abs(median(R[n]["total"] / I[n]["total_par_s"] for n in R) - j["ratio"]),
                                     abs(median(I[n]["total_seq_s"] / R[n]["total"] for n in R) - j["speedup"]), abs(len(R) - j["n"])))
            for n in R:
                warm[ds].append(R[n]["calib"] / I[n]["calib_par_s"])
                bad("tổng khác tổng các phần", abs(R[n]["total"] - R[n]["base"] - R[n]["score"] - R[n]["calib"]))
    print("hiệu chỉnh song song, đo thật / ước tính, trung vị:", {k: round(median(v), 2) for k, v in warm.items()}, "| lớn nhất:", {k: round(max(v), 2) for k, v in warm.items()})
    size = {"fresh1": "1.000", "fresh5": "5.000", "fresh10": "10.000", "scale10": "10.000"}
    by = defaultdict(dict)
    for (impl, mode, ds, m), R in run.items():
        if impl == "fast":
            by[size[ds], m, mode].update(R)
    same = 0
    for (s, m, mode), R in by.items():
        j = G["scale"][s + "|" + m][mode]
        bad("bảng theo cỡ", max(abs(median(r[a] for r in R.values()) - j[a]) for a in ("base", "score", "calib", "total")) + abs(max(r["peak_pss_mb"] for r in R.values()) - j["mem"]))
        if mode == "seq":
            two = by.get((s, m, "par5"), {})
            same += sum(R[n]["threshold"] == two[n]["threshold"] and R[n]["adds"] == two[n]["adds"] for n in two)
            if two:
                bad("tăng tốc", abs(median(R[n]["total"] / two[n]["total"] for n in two) - G["scale"][s + "|" + m]["speedup"]))
    ref = {(r["method"], r["net_id"], r["rule"]): r for r in rows("scores_g6.csv")}
    keys = [(ds, m, n) for (impl, mode, ds, m), R in run.items() if (impl, mode) == ("fast", "seq") for n in R]
    adds = defaultdict(list)
    with ProcessPoolExecutor(5) as pool:
        for (ds, m, n), out in pool.map(quality, keys):
            for rule, v in out.items():
                r = ref.pop((m, n, rule))
                bad("onmi", abs(v[0] - float(r["onmi"])))
                bad("số mức, chấm, sai", abs(v[1] - int(r["added"])) + abs(v[2] - int(r["graded"])) + abs(v[3] - int(r["false_adds"])))
            adds[size[ds], m].append(out["NR"][1])
    print("1 nhân và 5 nhân trùng kết quả:", same, "| phủ đã chấm lại:", len(keys), "| dòng điểm chưa so:", len(ref))
    print("lệch lớn nhất:", {k: float("%.2g" % v) for k, v in worst.items()})
    print("số mức NR thêm mỗi mạng:", {" ".join(k): v for k, v in sorted(adds.items())})
    # số mũ theo N của tổng thời gian 1 nhân, từ 1.000 đến 10.000
    print("số mũ theo N:", {m: round(math.log10(median(r["total"] for r in by["10.000", m, "seq"].values()) / median(r["total"] for r in by["1.000", m, "seq"].values())), 2)
                            for m in ("oslom", "clusterone", "infomap", "slpa", "bigclam", "danmf")})


if __name__ == "__main__":
    if sys.argv[1] == "time":
        time_check()
    else:
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(far_one, JOBS))
