# E28: OT thô đến mịn. Đỉnh gom thành nhóm bằng ghép cạnh nặng; OT thô tính giữa hồ sơ đã cộng theo nhóm, nhân hệ số gamma
# (phân vị gamma_q của tỉ số mịn / thô trên 200 cặp đầu); cặp đứng đầu hàng đợi theo khóa thô và cặp tốt nhất của mỗi nhóm vừa
# gộp được tính OT mịn, và chỉ khóa mịn mới được gộp. gamma_q thấp: gần với kết quả chính xác; cao: ít lần OT mịn hơn.
from __future__ import annotations

import heapq
import time
from collections import defaultdict

import numpy as np

from dotccm.diffusion import Profiles, candidates, cap_normalize, overlap
from dotccm.hierarchy import Dendrogram
from dotccm.transport import FastGroundCost, sinkhorn_value

LEVELS = 3
COARSE_ITERS = 20
GAMMA_PAIRS = 200
GAMMA_SEED = 2800


def heavy_edge_groups(profiles, levels=LEVELS):
    pos = {u: i for i, u in enumerate(profiles.nodes)}
    label = np.arange(len(pos))
    adj = [{pos[v]: w for v, w in profiles.adjacency[u]} for u in profiles.nodes]
    for _ in range(levels):
        mate = [-1] * len(adj)
        for a in range(len(adj)):
            if mate[a] >= 0:
                continue
            free = [(w, -b) for b, w in adj[a].items() if mate[b] < 0 and b != a]
            mate[a] = a
            if free:
                b = -max(free)[1]
                mate[a], mate[b] = b, a
        new, k = np.full(len(adj), -1), 0
        for a in range(len(adj)):
            if new[a] < 0:
                new[a] = new[mate[a]] = k
                k += 1
        nxt = [defaultdict(float) for _ in range(k)]
        for a, row in enumerate(adj):
            for b, w in row.items():
                if new[a] != new[b]:
                    nxt[new[a]][int(new[b])] += w
        adj, label = [dict(r) for r in nxt], new[label]
    return label


class CoarseCost:
    def __init__(self, profiles, fine, levels=LEVELS):
        import scipy.sparse as sp
        self.label = heavy_edge_groups(profiles, levels)
        self.pos, self.eta = fine.pos, fine.eta
        n, k = len(self.label), int(self.label.max()) + 1
        rows, cols, gain = [], [], []
        for u, row in fine._cost.items():
            for v, c in row.items():
                rows.append(self.pos[u])
                cols.append(self.pos[v])
                gain.append(fine.c_max - c)
        G = sp.csr_matrix((gain, (rows, cols)), shape=(n, n))
        A = sp.csr_matrix((np.ones(n), (np.arange(n), self.label)), shape=(n, k))
        size = np.asarray(A.sum(0)).ravel()
        self.cost = fine.c_max - (A.T @ G @ A).toarray() / np.outer(size, size)
        np.fill_diagonal(self.cost, 0.0)
        self.groups = k

    def project(self, sig):
        acc = defaultdict(float)
        for u, m in sig.items():
            acc[int(self.label[self.pos[u]])] += m
        keys = np.array(sorted(acc))
        mass = np.array([acc[x] for x in keys])
        return keys, mass / mass.sum()

    def __call__(self, a, b):
        M = self.cost[np.ix_(a[0], b[0])]
        if min(M.shape) == 1:
            return float(a[1] @ M @ b[1])
        value = sinkhorn_value(a[1], b[1], M, self.eta, COARSE_ITERS)
        return value if np.isfinite(value) else 0.0


def agglomerate(profiles, cand, fine, coarse, beta, gamma_q, stats):
    nodes = profiles.nodes
    index = {u: i for i, u in enumerate(nodes)}
    sig = {i: profiles.signatures[u] for i, u in enumerate(nodes)}
    proj = {i: coarse.project(s) for i, s in sig.items()}
    size = {i: 1 for i in sig}
    damp = lambda a, b: 1.0 + beta * overlap(sig[a], sig[b])
    pairs = [(index[u], index[v]) for u, v in sorted(cand, key=lambda p: (str(p[0]), str(p[1])))]
    rng = np.random.default_rng(GAMMA_SEED)
    ratio = []
    for k in rng.choice(len(pairs), min(GAMMA_PAIRS, len(pairs)), replace=False):
        a, b = pairs[k]
        c = coarse(proj[a], proj[b])
        if c > 0:
            ratio.append(fine(sig[a], sig[b]) / c)
    gamma = float(np.quantile(ratio, gamma_q)) if ratio else 1.0
    stats.update(gamma=gamma, groups=coarse.groups, coarse_calls=0, fine_calls=len(ratio))
    heap, counter = [], 0
    neighbors = defaultdict(set)

    def push(a, others):
        nonlocal counter
        stats["coarse_calls"] += len(others)
        keys = [gamma * coarse(proj[a], proj[b]) / damp(a, b) for b in others]
        best = min(range(len(keys)), key=lambda i: (keys[i], i)) if a >= len(nodes) and keys else None
        for i, (key, b) in enumerate(zip(keys, others)):
            if i == best:
                stats["fine_calls"] += 1
                key = fine(sig[a], sig[b]) / damp(a, b)
            heapq.heappush(heap, (key, counter, a, b, i == best))
            counter += 1
    for a, b in pairs:
        neighbors[a].add(b)
        neighbors[b].add(a)
        push(a, [b])
    dend = Dendrogram(leaves=[[u] for u in nodes])
    nxt = len(nodes)
    while heap:
        key, cnt, a, b, exact = heapq.heappop(heap)
        if a not in sig or b not in sig:
            continue
        if not exact:
            stats["fine_calls"] += 1
            heapq.heappush(heap, (fine(sig[a], sig[b]) / damp(a, b), cnt, a, b, True))
            continue
        merged = defaultdict(float)
        for c in (a, b):
            for u, m in sig[c].items():
                merged[u] += size[c] * m
        new, nxt = nxt, nxt + 1
        sig[new] = cap_normalize(dict(merged), profiles.s_max)
        proj[new] = coarse.project(sig[new])
        size[new] = size[a] + size[b]
        for c in (a, b):
            del sig[c], proj[c]
        dend.merges.append((a, b, max(key, 0.0)))
        live = {x for x in (neighbors[a] | neighbors[b]) - {a, b} if x in sig}
        neighbors[new] = live
        for x in sorted(live):
            neighbors[x].add(new)
        push(new, sorted(live))
    return dend


def phase_one(g, cfg):
    T = {}
    t0 = time.perf_counter()
    prof = Profiles(g, cfg["alpha"], cfg["eps"], cfg["s_max"])
    T["A_signatures"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    cand = candidates(prof, cfg["knn"])
    T["B_candidates"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    fine = FastGroundCost(prof, cfg["radius_hops"], cfg["eta_factor"])
    fine.iters, fine.topk = cfg.get("ot_iters", fine.iters), cfg.get("ot_topk", fine.topk)
    T["C_costs"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    stats = {}
    dend = agglomerate(prof, cand, fine, CoarseCost(prof, fine), cfg["beta"], cfg["gamma_q"], stats)
    T["C_merge"] = time.perf_counter() - t0
    return prof, fine, dend, T, stats
