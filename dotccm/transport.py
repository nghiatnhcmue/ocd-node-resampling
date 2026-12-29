from __future__ import annotations

import heapq

import numpy as np
import ot


# chi phí nền: Dijkstra dừng ở độ sâu r; gọi như hàm để có W_eta giữa hai hồ sơ
class GroundCost:
    def __init__(self, profiles, radius_hops, eta_factor):
        self.adjacency = profiles.adjacency
        self.calls = 0
        self._cost = {}
        max_cost = 0.0
        for source in profiles.nodes:
            reached = self._truncated_dijkstra(source, radius_hops)
            self._cost[source] = reached
            if reached:
                max_cost = max(max_cost, max(reached.values()))
        self.c_max = 1.25 * max_cost if max_cost > 0 else 1.0
        costs = [c for row in self._cost.values() for c in row.values() if c > 0]
        self.eta = eta_factor * float(np.median(costs)) if costs else 0.05

    def _truncated_dijkstra(self, source, radius_hops):
        best = {source: (0.0, 0)}
        heap = [(0.0, 0, str(source), source)]
        while heap:
            dist, hops, _, node = heapq.heappop(heap)
            if (dist, hops) != best.get(node, (None, None)):
                continue
            if hops >= radius_hops:
                continue
            for nbr, w in self.adjacency[node]:
                nd = dist + 1.0 / w
                nh = hops + 1
                if nbr not in best or nd < best[nbr][0]:
                    best[nbr] = (nd, nh)
                    heapq.heappush(heap, (nd, nh, str(nbr), nbr))
        return {node: d for node, (d, _) in best.items()}

    def cost(self, i, j):
        if i == j:
            return 0.0
        return self._cost.get(i, {}).get(j, self.c_max)

    def __call__(self, sig_a, sig_b):
        self.calls += 1
        keys_a = sorted(sig_a, key=str)
        keys_b = sorted(sig_b, key=str)
        a = np.array([sig_a[k] for k in keys_a], dtype=np.float64)
        b = np.array([sig_b[k] for k in keys_b], dtype=np.float64)
        a /= a.sum()
        b /= b.sum()
        cost = np.array([[self.cost(i, j) for j in keys_b] for i in keys_a], dtype=np.float64)
        if min(len(keys_a), len(keys_b)) < 10:
            return float(ot.emd2(a, b, cost))
        value = float(ot.sinkhorn2(a, b, cost, reg=self.eta, numItermax=200))
        if not np.isfinite(value):
            value = float(ot.emd2(a, b, cost))
        return value


# Cùng phép tính với GroundCost (cùng chi phí, cùng vòng lặp Sinkhorn của POT 0.9.7, cùng điểm dừng), cho giá trị trùng
# từng bit nhưng ít chi phí Python hơn: ma trận chi phí lấy theo chỉ số từ một ma trận thưa, kiểm tra số học mỗi 10 vòng
# (khi gặp lỗi thì chạy lại 10 vòng đó với kiểm tra từng vòng như POT).
# iters < 200 (Sinkhorn dừng sớm) và topk (chỉ giữ topk khối lượng lớn nhất của mỗi hồ sơ khi tính OT) là các xấp xỉ
# của hướng 3; mặc định (200, None) là phép tính chính xác như trên.
class FastGroundCost(GroundCost):
    iters = 200
    topk = None

    def __init__(self, profiles, radius_hops, eta_factor):
        super().__init__(profiles, radius_hops, eta_factor)
        import scipy.sparse as sp
        self.pos = {node: i for i, node in enumerate(profiles.nodes)}
        rows, cols, idx, vals = [], [], [], [self.c_max]
        for i, row in self._cost.items():
            for j, c in row.items():
                rows.append(self.pos[i])
                cols.append(self.pos[j])
                idx.append(len(vals))
                vals.append(c)
        n = len(profiles.nodes)
        self._index = sp.csr_matrix((np.array(idx, dtype=np.int64), (rows, cols)), shape=(n, n))
        self._vals = np.array(vals, dtype=np.float64)

    def matrix(self, keys_a, keys_b):
        ia = np.array([self.pos[k] for k in keys_a])
        ib = np.array([self.pos[k] for k in keys_b])
        cost = self._vals[self._index[ia][:, ib].toarray()]
        cost[ia[:, None] == ib[None, :]] = 0.0
        return cost

    def __call__(self, sig_a, sig_b):
        if self.topk:
            sig_a, sig_b = _top(sig_a, self.topk), _top(sig_b, self.topk)
        keys_a = sorted(sig_a, key=str)
        keys_b = sorted(sig_b, key=str)
        a = np.array([sig_a[k] for k in keys_a], dtype=np.float64)
        b = np.array([sig_b[k] for k in keys_b], dtype=np.float64)
        a /= a.sum()
        b /= b.sum()
        cost = self.matrix(keys_a, keys_b)
        if min(len(keys_a), len(keys_b)) < 10:
            return float(ot.emd2(a, b, cost))
        value = sinkhorn_value(a, b, cost, self.eta, self.iters)
        if not np.isfinite(value):
            value = float(ot.emd2(a, b, cost))
        return value


def _top(sig, k):
    if len(sig) <= k:
        return sig
    return dict(sorted(sig.items(), key=lambda kv: (-kv[1], str(kv[0])))[:k])


def _plan_cost(u, K, v, M):
    return float(np.sum(M * (u.reshape((-1, 1)) * K * v.reshape((1, -1)))))


def sinkhorn_value(a, b, M, reg, num_iter, stop=1e-9):
    K = np.exp(M / (-reg))
    Kp = (1 / a).reshape(-1, 1) * K
    u = np.ones(len(a)) / len(a)
    v = np.ones(len(b)) / len(b)
    ii = 0
    while ii < num_iter:
        u0, v0, start = u, v, ii
        end = min(ii + 10, num_iter) if ii else 1
        with np.errstate(all="ignore"):
            while ii < end:
                KtU = np.dot(K.T, u)
                v = b / KtU
                u = 1.0 / np.dot(Kp, v)
                ii += 1
            bad = not (np.isfinite(u).all() and np.isfinite(v).all())
        if bad:
            u, v, ii = u0, v0, start
            with np.errstate(all="ignore"):
                while ii < end:
                    uprev, vprev = u, v
                    KtU = np.dot(K.T, u)
                    v = b / KtU
                    u = 1.0 / np.dot(Kp, v)
                    if np.any(KtU == 0) or not (np.isfinite(u).all() and np.isfinite(v).all()):
                        return _plan_cost(uprev, K, vprev, M)
                    if ii % 10 == 0 and np.linalg.norm(np.einsum("i,ij,j->j", u, K, v) - b) < stop:
                        return _plan_cost(u, K, v, M)
                    ii += 1
            continue
        if (ii - 1) % 10 == 0 and np.linalg.norm(np.einsum("i,ij,j->j", u, K, v) - b) < stop:
            break
    return _plan_cost(u, K, v, M)
