# Gói 7, phần lý thuyết: kiểm các cận trong results/q1/THEORY.md bằng mô phỏng và bằng đỉnh null thật của E34 và fresh4.
#   python3 -m experiments.q1_theory sim     mô phỏng, ghi results/q1/theory_sim.json
#   python3 -m experiments.q1_theory real    FAR đo được so với cận, ghi results/q1/theory_real.json
from __future__ import annotations

import settings as S

import argparse
import statistics

import numpy as np

from bench import jobs
from experiments import explore_final as FN, q1_common as Q

ALPHA = FN.ALPHA
REPS = 100000
SEED = 2090


def bound(m, alpha=ALPHA):
    return (int(np.floor(alpha * m + 1e-9)) + 1) / (m + 1)


# Z: (lặp, m + 1), cột 0 là đỉnh cần kiểm. Trả về có vượt ngưỡng không, cho quy tắc của NR (đếm k = floor(αm)) và quy tắc thứ hạng (floor(α(m+1)) - 1)
def exceed(Z, floor=None, alpha=ALPHA):
    m = Z.shape[1] - 1
    ge = (Z[:, 1:] >= Z[:, :1]).sum(1)
    ok = np.ones(len(Z), dtype=bool) if floor is None else Z[:, 0] >= floor
    return (ge <= np.floor(alpha * m + 1e-9)) & ok, (ge + 1 <= alpha * (m + 1) + 1e-9) & ok


# điểm null: phần lớn bằng 0 (không cạnh nào vào cộng đồng), phần còn lại mũ; ảnh hưởng chung của cả đồ thị làm các đỉnh phụ thuộc nhau nhưng vẫn hoán đổi được
def draw(rng, reps, m, shift=0.0, common=0.5):
    u = rng.normal(size=(reps, 1)) * common
    z = np.exp(u) * rng.exponential(0.35, size=(reps, m + 1)) * (rng.random((reps, m + 1)) < 0.7)
    if shift:  # với xác suất shift, đỉnh cần kiểm có phân bố khác hẳn: khoảng cách biến phân không quá shift
        z[:, 0] = np.where(rng.random(reps) < shift, z[:, 0] + 50.0, z[:, 0])
    return z


def sim(a):
    out = {"status": "ok", "alpha": ALPHA, "reps": REPS, "exchangeable": [], "shift": [], "select": []}
    rng = np.random.default_rng(SEED)
    chunks = 50
    for m in (50, 200, 600, 1000):
        for floor in (None, 0.5):
            x = np.zeros(2)
            for _ in range(chunks):
                n, r = exceed(draw(rng, REPS // chunks, m), floor)
                x += (n.sum(), r.sum())
            out["exchangeable"].append({"m": m, "floor": floor, "nr": x[0] / REPS, "rank": x[1] / REPS, "bound": bound(m)})
    for eps in (0.0, 0.01, 0.03, 0.1):
        x = 0
        for _ in range(chunks):
            x += exceed(draw(rng, REPS // chunks, 1000, eps))[0].sum()
        out["shift"].append({"tv": eps, "nr": x / REPS, "bound": bound(1000) + eps * 1000 / 1001})
    # chọn trong L cách tính điểm độc lập: trên phần tách riêng, hoặc trên chính các điểm hiệu chỉnh (lấy cách làm đỉnh cần kiểm dễ qua nhất)
    for L in (1, 2, 5, 9):
        m, reps = 200, 4000
        hit = np.zeros(2)
        for _ in range(5):
            Z = np.stack([draw(rng, reps, m) for _ in range(L)], 1)
            ex = np.stack([exceed(Z[:, i])[0] for i in range(L)], 1)
            pick = rng.integers(0, L, reps)
            hit += (ex[np.arange(reps), pick].sum(), ex.any(1).sum())
        out["select"].append({"L": L, "m": m, "split": hit[0] / (5 * reps), "same": hit[1] / (5 * reps), "bound": bound(m), "union": min(1.0, L * bound(m))})
    jobs.write_json(Q.OUT / "theory_sim.json", out)
    for k in ("exchangeable", "shift", "select"):
        for r in out[k]:
            print(k, r)


# mỗi đồ thị null có tập F biết trước: FAR của NR, m thật (tổng cỡ các phần không rỗng), cận của mệnh đề 2, và phần vượt cận.
# FAR trừ cận là cận dưới của khoảng cách biến phân trung bình cần có để giải thích con số đó
def real(a):
    from experiments import q1_gate as G7
    rows = []
    for kind in Q.KINDS:
        for m in Q.MAIN:
            for n in FN.extra_nets("fresh3", kind):
                r = jobs.read_ok(FN.path(kind, "fresh3", m, n))
                if r:
                    size = sum(s for s, k in zip(r["fold_sizes"], r["kept_folds"]["raw"]) if k > 0)
                    rows.append({"set": "fresh3", "kind": kind, "method": m, "far": r["rates"]["D"]["F_nodes"], "m": size})
    if G7.LOCK.exists() and G7.scores_path("held").exists():
        for kind, n in G7.graphs(G7.HELD):
            for m in Q.MAIN if kind != "net" else ():
                r = jobs.read_ok(G7.path(kind, G7.HELD, m, n))
                if r:
                    F = set(r["F"])
                    add = G7.apply(r, ("NR",))[1]
                    rows.append({"set": "fresh4", "kind": kind, "method": m, "far": len({u for u, _ in add if u in F}) / len(F), "m": sum(f["size"] for f in r["folds"] if f["kept"] > 0)})
    out = {"status": "ok", "groups": {}}
    for ds in ("fresh3", "fresh4"):
        for kind in Q.KINDS:
            for m in Q.MAIN:
                g = [r for r in rows if (r["set"], r["kind"], r["method"]) == (ds, kind, m)]
                if g:
                    b = [bound(r["m"]) if r["m"] else 0.0 for r in g]
                    f = [r["far"] for r in g]
                    out["groups"]["%s|%s|%s" % (ds, kind, m)] = {"n": len(g), "far": statistics.mean(f), "far_max": max(f), "bound": statistics.mean(b),
                                                                "gap": statistics.mean(f) - statistics.mean(b), "above": sum(x > y for x, y in zip(f, b)), "no_folds": sum(r["m"] == 0 for r in g)}
    jobs.write_json(Q.OUT / "theory_real.json", out)
    for k, v in out["groups"].items():
        print(k, {x: round(y, 4) for x, y in v.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("sim", "real"))
    a = ap.parse_args()
    {"sim": sim, "real": real}[a.cmd](a)
