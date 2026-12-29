from __future__ import annotations

import numpy as np

# E14: W1 trên cây khung nhỏ nhất của đồ thị (độ dài cạnh 1/w), thay cho W_eta của Sinkhorn.
# Các thành phần liên thông nối vào một gốc ảo bằng cạnh dài L = khoảng cách lớn nhất tới gốc thành phần.


class TreeCost:
    def __init__(self, profiles):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import depth_first_order, minimum_spanning_tree
        nodes = list(profiles.nodes)
        self.idx = {u: i for i, u in enumerate(nodes)}
        self.calls = 0
        n = len(nodes)
        r, c, ln = [], [], []
        for u in nodes:
            for v, w in profiles.adjacency[u]:
                i, j = self.idx[u], self.idx[v]
                if i < j:
                    r.append(i)
                    c.append(j)
                    ln.append(1.0 / w)
        T = minimum_spanning_tree(coo_matrix((ln, (r, c)), shape=(n, n)).tocsr())
        T = (T + T.T).tocsr()
        root = n
        parent = np.full(n + 1, root, dtype=np.int64)
        dist = np.zeros(n + 1)
        depth = np.zeros(n + 1, dtype=np.int64)
        tin = np.zeros(n + 1, dtype=np.int64)
        size = np.ones(n + 1, dtype=np.int64)
        seen = np.zeros(n, dtype=bool)
        clock = 1
        roots = []
        for s in range(n):
            if seen[s]:
                continue
            order, pred = depth_first_order(T, s, directed=False, return_predecessors=True)
            roots.append(s)
            for v in order:
                seen[v] = True
                tin[v] = clock
                clock += 1
                p = pred[v]
                if p >= 0:
                    parent[v] = p
                    dist[v] = dist[p] + T[p, v]
                    depth[v] = depth[p] + 1
                else:
                    depth[v] = 1
            for v in order[::-1]:
                if pred[v] >= 0:
                    size[pred[v]] += size[v]
        size[root] = n + 1
        L = float(dist[:n].max()) if n else 1.0
        L = L if L > 0 else 1.0
        dist[:n] += L
        self.parent, self.dist, self.depth, self.tin, self.size, self.root = parent, dist, depth, tin, size, root
        self.c_max = 2.0 * L
        self.eta = float(np.median(ln)) if ln else 0.0
        lg = max(1, int(depth.max()).bit_length())
        up = [parent]
        for _ in range(lg):
            up.append(up[-1][up[-1]])
        self.up = up

    def _lca(self, a, b):
        d = self.depth
        swap = d[a] < d[b]
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        diff = d[a] - d[b]
        for k in range(len(self.up)):
            m = ((diff >> k) & 1).astype(bool)
            a = np.where(m, self.up[k][a], a)
        for k in range(len(self.up) - 1, -1, -1):
            ua, ub = self.up[k][a], self.up[k][b]
            m = ua != ub
            a = np.where(m, ua, a)
            b = np.where(m, ub, b)
        return np.where(a == b, a, self.up[0][a])

    def __call__(self, sig_a, sig_b):
        self.calls += 1
        sa = sum(sig_a.values())
        sb = sum(sig_b.values())
        mass = {}
        for k, x in sig_a.items():
            mass[self.idx[k]] = x / sa
        for k, x in sig_b.items():
            i = self.idx[k]
            mass[i] = mass.get(i, 0.0) - x / sb
        ids = np.array(sorted(mass, key=lambda i: self.tin[i]), dtype=np.int64)
        if len(ids) > 1:
            extra = self._lca(ids[:-1], ids[1:])
            ids = np.unique(np.concatenate([ids, extra]))
            ids = ids[np.argsort(self.tin[ids], kind="stable")]
        tin, size, dist = self.tin, self.size, self.dist
        vpar = {}
        stack = [int(ids[0])]
        for v in ids[1:]:
            v = int(v)
            while not (tin[stack[-1]] <= tin[v] < tin[stack[-1]] + size[stack[-1]]):
                stack.pop()
            vpar[v] = stack[-1]
            stack.append(v)
        acc = {int(v): mass.get(int(v), 0.0) for v in ids}
        total = 0.0
        for v in ids[::-1]:
            v = int(v)
            p = vpar.get(v)
            if p is None:
                continue
            total += (dist[v] - dist[p]) * abs(acc[v])
            acc[p] += acc[v]
        return total
