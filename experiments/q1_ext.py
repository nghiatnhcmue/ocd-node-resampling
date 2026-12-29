# Phần dùng chung của gói 4 đến 7 (kế hoạch: results/q1/PLAN_G4.md đến PLAN_G7.md): chấm nhiều biến thể điểm trong một lượt, tín hiệu cổng,
# bản ghi đủ để tính mọi ngưỡng ngoại tuyến, chạy việc có báo lỗi.
from __future__ import annotations

import settings as S

import json
import sys
from pathlib import Path

import numpy as np

from bench import jobs
from experiments import explore_final as FN, explore_fold as FO, q1_common as Q

KEEP = 0.5  # sàn của NR; ngưỡng không bao giờ thấp hơn nên ô dưới sàn không cần lưu
# biến thể EM: (số bước, khởi tạo, có thành phần nền). E60 là NR của bài
EM = {"E60": (60, "đều", True), "E5": (5, "đều", True), "E20": (20, "đều", True), "E200": (200, "đều", True),
      "STR": (60, "strength", True), "NOBG": (60, "đều", False)}


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=float))
    tmp.replace(path)


# phủ, lỗi, bản cài đặt thật sự đã chạy (BigCLAM có thể lặng lẽ chuyển sang karateclub)
def detect(method, g):
    import methods
    try:
        cover, info = methods.load(method).run(g)
        return [set(int(x) for x in c) for c in cover if c], None, (info or {}).get("implementation")
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, e), None


# tỉ phần theo từng biến thể EM, chỉ cho các đỉnh trong mask. E60 trùng competitive.shares
def shares(g, model, cover, mask, names=("E60",)):
    from dotccm import competitive
    member = competitive.membership(model, cover)
    d = model.d
    vol = member.T.astype(float) @ d
    adj = {}
    for u, v, w in g.edges(data="weight"):
        i, j = model.idx[u], model.idx[v]
        if i != j:
            if mask[i]:
                adj.setdefault(i, []).append((j, float(w)))
            if mask[j]:
                adj.setdefault(j, []).append((i, float(w)))
    group = {}
    for a in names:
        steps, init, bg = EM[a]
        group.setdefault((init, bg), {})[steps] = a
    PI = {a: np.zeros(member.shape) for a in names}
    for u, nbrs in adj.items():
        js = np.array([j for j, _ in nbrs])
        w = np.array([x for _, x in nbrs])
        w = w / w.mean()
        cs = np.nonzero(member[js].any(0) | member[u])[0]
        if not len(cs):
            continue
        den = np.maximum(vol[cs] - np.where(member[u, cs], d[u], 0.0), 1e-9)
        X = member[js][:, cs] * d[js][:, None] / den
        Z = np.hstack([(d[js] / d.sum())[:, None], X])
        for (init, bg), at in group.items():
            A, ww = (Z, w)
            if not bg:
                has = X.any(1)
                if not has.any():
                    continue
                A, ww = X[has], w[has]
            k = A.shape[1]
            pi = np.full(k, 1.0 / k)
            if init == "strength":
                t = (member[js][:, cs] * w[:, None]).sum(0)
                if t.sum() > 0:
                    pi[1:] = t / t.sum() * (k - 1) / k
            for s in range(1, max(at) + 1):
                z = A * pi
                z /= z.sum(1, keepdims=True)
                pi = (z * ww[:, None]).sum(0) / ww.sum()
                if s in at:
                    PI[at[s]][u, cs] = pi[1:] if bg else pi
    return {a: x / np.maximum(x.max(1, keepdims=True), 1e-12) for a, x in PI.items()}


# p theo số cạnh: P{Poisson(Λ_d) >= T_d}, như q2_supplement.degree_pvalues, chỉ ở các hàng trong mask
def degree_p(model, cores, E, member, mask):
    from scipy.stats import poisson
    d, D = model.d, model.dT
    out = np.ones(E.shape)
    for c, js in enumerate(cores):
        js = js[d[js] > 0]
        r = np.nonzero((E[:, c] > 0) & ~member[:, c] & mask)[0]
        if not len(r) or not len(js):
            continue
        p = np.minimum(1.0, d[r][:, None] * d[js][None, :] / D)
        lam = np.full(p.shape, 700.0)
        soft = p < 1.0
        lam[soft] = -np.log1p(-p[soft])
        out[r, c] = np.minimum(1.0, poisson.sf(E[r, c] - 1, lam.sum(1)) + 1e-12)
    return out


# điểm của mọi biến thể trong keys; hàng ngoài rows và ô thành viên nhận -inf.
# C: NR. JOINT: max(p_w, p_d). PRAW_C, BH_ONLY, COMP_ONLY, FRAC_C, LFM: như q2_supplement.ext_scores. EM:<tên>: NR với biến thể EM
def score(g, cover, rows=None, keys=("C",)):
    from dotccm import competitive, cpoisson
    from dotccm.ccm import CCM
    n = g.number_of_nodes()
    keep = [j for j, c in enumerate(cover) if 2 <= len(c) <= n / 2]
    if not keep:
        return None
    kept = [set(cover[j]) for j in keep]
    mask = np.ones(n, dtype=bool) if rows is None else rows
    model = CCM(g)
    law = cpoisson.make_law(g, model, "gamma")
    T, E, member = cpoisson.pair_stats(g, kept, model)
    core = [np.array(sorted(model.idx[v] for v in c), dtype=int) for c in kept]
    r, c = np.nonzero((T > 0) & mask[:, None] & ~member)
    ok = (model.s[r] > 0) & (model.sT > 0)
    r, c = r[ok], c[ok]
    Pw = np.ones(T.shape)
    if len(r):
        par = [cpoisson._pair_params(model, i, core[j]) for i, j in zip(r, c)]
        Pw[r, c] = Q.fast_tails(T[r, c], [a for a, _ in par], [b for _, b in par], law)
    names = tuple(dict.fromkeys(["E60"] + [k[3:] for k in keys if k.startswith("EM:")]))
    share = shares(g, model, kept, mask, names)
    idx = np.nonzero(mask)[0]
    bh = lambda P: competitive.bh_adjusted(P[idx], member[idx])
    B = bh(Pw)
    lg = lambda P: -np.log10(np.maximum(P, competitive.P_FLOOR))
    out = {"keep": keep, "nodes": [int(u) for u in model.nodes], "n": n, "member": member}

    def put(k, sub):
        x = np.full(T.shape, -np.inf)
        x[idx] = np.where(member[idx], -np.inf, sub)
        out[k] = x
    for k in keys:
        if k == "C":
            put(k, lg(B) * share["E60"][idx])
        elif k.startswith("EM:"):
            put(k, lg(B) * share[k[3:]][idx])
        elif k == "JOINT":
            put(k, lg(bh(np.maximum(Pw, degree_p(model, core, E, member, mask)))) * share["E60"][idx])
        elif k == "PRAW_C":
            put(k, lg(Pw[idx]))
        elif k == "BH_ONLY":
            put(k, lg(B))
        elif k == "COMP_ONLY":
            put(k, lg(Pw[idx]) * share["E60"][idx])
        elif k == "FRAC_C":
            s = model.s[idx][:, None]
            put(k, np.divide(T[idx], s, out=np.zeros((len(idx), len(keep))), where=s > 0))
        elif k == "LFM":
            s, M = model.s[:, None], member.astype(float)
            kin, vol = (T * M).sum(0), (s * M).sum(0)
            gain = ((kin[None, :] + 2 * T) * vol[None, :] > kin[None, :] * (vol[None, :] + s)) & (T > 0)
            put(k, np.where(gain, 1.0, -np.inf)[idx])
        else:
            raise ValueError(k)
    return out


# (µ̂t, µ̂w) từ chính phủ: phần cạnh và phần trọng số của mỗi đỉnh được gán đi ra ngoài mọi cộng đồng của nó, trung bình theo đỉnh
def mixing(g, cover):
    n = g.number_of_nodes()
    kept = [c for c in cover if 2 <= len(c) <= n / 2]
    if not kept:
        return None
    idx = {u: i for i, u in enumerate(sorted(g))}
    M = np.zeros((n, len(kept)), dtype=bool)
    for j, c in enumerate(kept):
        M[[idx[u] for u in c], j] = True
    e = [(idx[u], idx[v], float(w)) for u, v, w in g.edges(data="weight") if u != v]
    if not e:
        return None
    a, b = np.array([x[0] for x in e]), np.array([x[1] for x in e])
    w = np.array([x[2] for x in e])
    same = np.concatenate([(M[a[i:i + 20000]] & M[b[i:i + 20000]]).any(1) for i in range(0, len(a), 20000)])
    tot = lambda x: np.bincount(a, x, n) + np.bincount(b, x, n)
    k, s = tot(np.ones(len(w))), tot(w)
    use = M.any(1) & (k > 0)
    if not use.any():
        return None
    return [float((1 - tot(same * 1.0)[use] / k[use]).mean()), float((1 - tot(same * w)[use] / s[use]).mean())]


# ô (đỉnh, cộng đồng, C, JOINT) có C >= sàn. JOINT <= C nên mọi hỗn hợp (1 - λ)C + λ·JOINT >= sàn đều nằm trong danh sách
def pairs(sc):
    if sc is None:
        return []
    return [[sc["nodes"][i], sc["keep"][j], round(float(sc["C"][i, j]), 7), round(float(max(sc["JOINT"][i, j], 0.0)), 7)]
            for i, j in zip(*np.nonzero(sc["C"] >= KEEP))]


# một lượt chạy lại trên đồ thị h, chấm các đỉnh trong mask (None: mọi đỉnh)
def rerun(h, method, mask=None):
    t0 = jobs.clock()
    cover, err, impl = detect(method, h)
    t1 = jobs.clock()
    sc = score(h, cover, mask, ("C", "JOINT"))
    return {"size": int(mask.sum()) if mask is not None else len(h), "kept": len(sc["keep"]) if sc else 0, "K": len(cover), "cells": pairs(sc),
            "gate": mixing(h, cover), "error": err, "impl": impl, "seconds": [t1 - t0, jobs.clock() - t1]}


# điểm lớn nhất của mỗi đỉnh với trộn λ
def tops(run, lam=0.0):
    best = {}
    for u, _, a, b in run["cells"]:
        best[u] = max(best.get(u, 0.0), (1 - lam) * a + lam * b)
    return list(best.values())


def threshold(runs, lam=0.0, alpha=FN.ALPHA, policy="drop", floor=Q.FLOOR):
    return Q.threshold([dict(r, tops=tops(r, lam)) for r in runs], alpha, policy, floor)


def adds(cells, t, lam=0.0):
    return [(u, j) for u, j, a, b in cells if (1 - lam) * a + lam * b >= t] if np.isfinite(t) else []


# phần chia như NR: mỗi đỉnh vào đúng một phần, rút lại từng phần; seed = FO.SEED và K = 5 là NR của bài
def parts(g, k=FO.FOLDS, seed=FO.SEED):
    rng = np.random.default_rng(seed)
    part = rng.permutation(g.number_of_nodes()) % k
    for f in range(k):
        yield part == f, FO.redraw(g, part == f, rng)


# chạy việc rồi báo lỗi thật: jobs.run chỉ trả mã thoát, không dừng
def run_jobs(module, todo, path_of, name, workers, log_of, time_limit=Q.TIME_LIMIT, heavy=None, large_workers=1):
    todo = [tuple(str(x) for x in j) for j in todo]
    if todo:
        jobs.run(module, todo, workers=workers, name=name, time_limit=time_limit, heavy=heavy, large_workers=large_workers,
                 on_fail=lambda j, rc, s: jobs.failure(path_of(j), rc, s, time_limit, job=list(j)), log_of=log_of)
    bad = [j for j in todo if not jobs.read_ok(path_of(j))]
    print("%s: %d việc, %d hỏng" % (name, len(todo), len(bad)), flush=True)
    for j in bad[:20]:
        print("  HỎNG", *j, flush=True)
    return bad


def stop_if(bad):
    if bad:
        sys.exit(1)
