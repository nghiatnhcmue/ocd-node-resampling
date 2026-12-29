from __future__ import annotations

import numpy as np

from dotccm.hierarchy import ROOT_FACTOR


def weighted_conductance(graph, members, total_weight):
    # C = V: phi = 1, không tính qua hiệu 2W - vol (phần dư số thực)
    if len(members) >= graph.number_of_nodes():
        return 1.0
    cut = 0.0
    vol = 0.0
    for node in members:
        for nbr in graph.neighbors(node):
            weight = float(graph[node][nbr].get("weight", 1.0))
            vol += weight
            if nbr not in members:
                cut += weight
    other = 2.0 * total_weight - vol
    denom = min(vol, other)
    if denom <= 0.0:
        return 1.0
    return min(cut / denom, 1.0)


def _dp_select(nodes, gains):
    # F(S) = max(Psi(S), F(X) + F(Y)), dựng lại từ gốc xuống
    f = [0.0] * len(nodes)
    pick_self = [True] * len(nodes)
    for idx, tree_node in enumerate(nodes):
        child_sum = sum(f[c] for c in tree_node.children)
        if tree_node.children and child_sum > gains[idx]:
            f[idx] = child_sum
            pick_self[idx] = False
        else:
            f[idx] = gains[idx]
    selected = []
    roots = set(range(len(nodes)))
    for tree_node in nodes:
        for child in tree_node.children:
            roots.discard(child)
    stack = sorted(roots, reverse=True)
    while stack:
        idx = stack.pop()
        if pick_self[idx] or not nodes[idx].children:
            if gains[idx] > 0.0 or not nodes[idx].children:
                selected.append(idx)
        else:
            stack.extend(nodes[idx].children)
    return selected


def select_psi(nodes, graph, total_weight):
    gains = []
    for tree_node in nodes:
        rho = 0.0
        if tree_node.h_death and tree_node.h_death > 0:
            rho = max(0.0, (tree_node.h_death - tree_node.h_birth) / tree_node.h_death)
        quality = 1.0 - weighted_conductance(graph, tree_node.members, total_weight)
        gains.append(rho * quality * len(tree_node.members))
    return _dp_select(nodes, gains)


def select_density(nodes, graph, total_weight):
    # biến thể bóc tách: mật độ có trọng số thay cho rho, giữ (1 - phi)|S|
    n = graph.number_of_nodes()
    w_max = max(float(d.get("weight", 1.0)) for _, _, d in graph.edges(data=True))
    gains = []
    for t in nodes:
        m = len(t.members)
        if m >= 2:
            internal = sum(float(d.get("weight", 1.0)) for _, _, d in graph.subgraph(t.members).edges(data=True))
            first = 2 * internal / (m * (m - 1) * w_max)
        else:
            first = 0.0
        phi = 0.0 if m == n else weighted_conductance(graph, t.members, total_weight)
        gains.append(first * (1.0 - phi) * len(t.members))
    return _dp_select(nodes, gains)


# E11: độ cố kết kiểu ClusterONE, w_in / (w_in + w_cut + p * w_tb * |S|), w_tb là trọng số cạnh trung bình
COH_P = 2.0


def coh_penalty(graph, p=COH_P):
    ws = [float(d.get("weight", 1.0)) for _, _, d in graph.edges(data=True)]
    return p * (sum(ws) / len(ws)) if ws else p


def cohesion(graph, members, penalty):
    cut = 0.0
    vol = 0.0
    for node in members:
        for nbr in graph.neighbors(node):
            weight = float(graph[node][nbr].get("weight", 1.0))
            vol += weight
            if nbr not in members:
                cut += weight
    w_in = (vol - cut) / 2.0
    den = w_in + cut + penalty * len(members)
    return w_in / den if den > 0 else 0.0


def select_coh(nodes, graph, penalty):
    gains = []
    for t in nodes:
        rho = 0.0
        if t.h_death and t.h_death > 0:
            rho = max(0.0, (t.h_death - t.h_birth) / t.h_death)
        gains.append(rho * cohesion(graph, t.members, penalty) * len(t.members))
    return _dp_select(nodes, gains)


# E11: cộng đồng phủ cỡ từ "min" tới dưới m vẫn được giữ khi độ cố kết không thấp hơn phân vị "quantile" của độ cố kết
# các cộng đồng cỡ >= m trên chính mạng đó; ít hơn 3 cộng đồng lớn thì không giữ thêm
def cohesive_small(graph, opts):
    pen = coh_penalty(graph, opts.get("p", COH_P))

    def keep(cover, m):
        big = [cohesion(graph, c, pen) for c in cover if len(c) >= m]
        if len(big) < 3:
            return set()
        th = float(np.quantile(big, opts["quantile"]))
        return {i for i, c in enumerate(cover) if opts["min"] <= len(c) < m and cohesion(graph, c, pen) >= th}
    return keep


def select_sets(dendrogram, graph, mode="psi", monotone=False, root_factor=ROOT_FACTOR):
    nodes = dendrogram.tree_nodes(root_factor, monotone)
    W = sum(float(d.get("weight", 1.0)) for _, _, d in graph.edges(data=True))
    if mode == "psi":
        ids = select_psi(nodes, graph, W)
    elif mode == "density":
        ids = select_density(nodes, graph, W)
    elif mode == "coh":
        ids = select_coh(nodes, graph, coh_penalty(graph))
    else:
        raise ValueError(mode)
    sel = [set(nodes[k].members) for k in ids]
    return sel if sel else [set(graph.nodes())]


# small_test = {"below": b, "q": q} (thăm dò): tập chọn có cỡ dưới b chỉ được giữ khi mọi đỉnh của nó nối vào phần còn
# lại của tập mạnh hơn kỳ vọng dưới CCM (p compound Poisson, BH trong tập ở mức q)
# "conditional": True dùng P(T >= t | T > 0), vì Pha I chỉ chọn tập mà mỗi đỉnh có cạnh vào phần còn lại;
# "thresholds": {k: c} giữ tập cỡ k khi max p <= c (ngưỡng hiệu chỉnh trên đồ thị null) thay cho q
# p-value theo đỉnh (đỉnh với phần còn lại của tập) cho từng tập; giữ tập khi max p <= q (kiểm định giao-hợp)
def small_set_pvalues(graph, sets, model=None, law=None, conditional=False):
    from dotccm import cpoisson
    from dotccm.ccm import CCM
    model = model or CCM(graph)
    law = law or cpoisson.make_law(graph, model, "gamma")
    out = []
    for s in sets:
        idx = np.array(sorted(model.idx[v] for v in s), dtype=int)
        ts, ps, fs = [], [], []
        for u in sorted(s):
            iu = model.idx[u]
            ts.append(sum(float(d["weight"]) for v, d in graph[u].items() if v in s and v != u))
            p, f = cpoisson._pair_params(model, iu, idx)
            ps.append(p)
            fs.append(f)
        pv = cpoisson.cp_tails(ts, ps, fs, law) if model.sT > 0 else np.ones(len(ts))
        if conditional:
            den = np.array([1.0 - np.prod(1.0 - np.minimum(p, 1.0)) for p in ps])
            pv = np.where(den > 0, np.minimum(1.0, pv / np.where(den > 0, den, 1.0)), 1.0)
        out.append(pv)
    return out


def filter_small(graph, selected, opts):
    from dotccm import cpoisson
    small = [s for s in selected if len(s) < opts["below"]]
    pvs = iter(small_set_pvalues(graph, small, conditional=opts.get("conditional", False)) if small else [])
    th = opts.get("thresholds")
    kept = []
    for s in selected:
        if len(s) >= opts["below"]:
            kept.append(s)
            continue
        p = next(pvs)
        if th is None:
            ok = cpoisson.bh_mask(p, opts["q"]).all()
        else:
            ok = float(np.max(p)) <= th.get(len(s), th.get(str(len(s)), 0.0))
        if ok:
            kept.append(s)
    return kept if kept else [set(graph.nodes())]


def cover_from_sets(nodes, sigs, selected, tau, m, keep_small=None):
    soft = {}
    for node in nodes:
        sig = sigs[node]
        masses = [sum(sig.get(x, 0.0) for x in community) for community in selected]
        total = sum(masses)
        soft[node] = [x / total for x in masses] if total > 0 else [0.0] * len(selected)
    cover = [set() for _ in selected]
    for node in nodes:
        row = soft[node]
        peak = max(row) if row else 0.0
        placed = False
        for idx, value in enumerate(row):
            if peak > 0 and value >= tau * peak:
                cover[idx].add(node)
                placed = True
        if not placed and row:
            fallback = row if max(row) > 0 else soft[node]
            cover[int(np.argmax(fallback))].add(node)
    extra = keep_small(cover, m) if keep_small else set()
    kept, dropped = [], []
    for i, community in enumerate(cover):
        if len(community) >= m or i in extra:
            kept.append(community)
        else:
            dropped.extend(community)
    if not kept:
        kept = [set(nodes)]
    for node in dropped:
        row = soft[node]
        order = np.argsort([-v for v in row])
        for idx in order:
            if len(cover[idx]) >= m and node not in kept[0]:
                target = selected[idx]
                for community in kept:
                    if community == cover[idx] or community >= target:
                        community.add(node)
                        break
                break
        else:
            kept[0].add(node)
    return kept


def extract_cores(cover, selected):
    pairs = []
    for i, c in enumerate(cover):
        for j, s in enumerate(selected):
            common = len(c & s)
            if common:
                pairs.append((-common, len(s - c), i, j))
    used_c, used_s = set(), set()
    cores = [set() for _ in cover]
    for _, _, i, j in sorted(pairs):
        if i not in used_c and j not in used_s:
            cores[i] = cover[i] & selected[j]
            used_c.add(i)
            used_s.add(j)
    return cores
