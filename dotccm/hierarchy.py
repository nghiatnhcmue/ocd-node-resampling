from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field

from dotccm.diffusion import cap_normalize, overlap

ROOT_FACTOR = 1.05


@dataclass
class TreeNode:
    members: set
    h_birth: float
    h_death: float | None = None
    children: list = field(default_factory=list)


@dataclass
class Dendrogram:
    leaves: list
    merges: list = field(default_factory=list)

    def tree_nodes(self, root_factor=ROOT_FACTOR, monotone=False):
        nodes = [TreeNode(set(leaf), 0.0) for leaf in self.leaves]
        for left, right, height in self.merges:
            # bao đơn điệu: H(cha) = max(d, H(con trái), H(con phải)), H(lá) = 0
            if monotone:
                height = max(height, nodes[left].h_birth, nodes[right].h_birth)
            nodes[left].h_death = height
            nodes[right].h_death = height
            parent = TreeNode(nodes[left].members | nodes[right].members, height)
            parent.children = [left, right]
            nodes.append(parent)
        max_height = max((h for _, _, h in self.merges), default=1.0)
        for node in nodes:
            if node.h_death is None:
                node.h_death = root_factor * max_height
        return nodes


# refine: khi có (cùng margin > 0), gộp theo dissimilarity rẻ nhưng các cặp có khóa trong khoảng margin của cặp nhỏ nhất
# được xếp lại bằng refine(sig) / (1 + refine_beta * ov); độ cao gộp vẫn theo khóa rẻ. trace nhận mỗi nhóm như vậy.
def agglomerate(profiles, cand, dissimilarity, beta, refine=None, refine_beta=0.0, margin=0.0, trace=None):
    nodes = profiles.nodes
    index = {node: i for i, node in enumerate(nodes)}
    clusters = {i: {"members": {node}, "sig": profiles.signatures[node], "alive": True, "size": 1}
                for i, node in enumerate(nodes)}

    def d_value(a, b):
        value = dissimilarity(clusters[a]["sig"], clusters[b]["sig"])
        ov = overlap(clusters[a]["sig"], clusters[b]["sig"])
        return value / (1.0 + beta * ov)

    neighbors = defaultdict(set)
    heap = []
    counter = 0
    for u, v in sorted(cand, key=lambda p: (str(p[0]), str(p[1]))):
        a, b = index[u], index[v]
        neighbors[a].add(b)
        neighbors[b].add(a)
        heapq.heappush(heap, (d_value(a, b), counter, a, b))
        counter += 1
    dendrogram = Dendrogram(leaves=[[node] for node in nodes])
    next_id = len(nodes)
    id_map = {i: i for i in range(len(nodes))}
    merges_done = 0
    refined = {}

    def alive(x):
        return clusters.get(x, {}).get("alive")

    def refine_value(a, b):
        if (a, b) not in refined:
            ov = overlap(clusters[a]["sig"], clusters[b]["sig"])
            refined[(a, b)] = refine(clusters[a]["sig"], clusters[b]["sig"]) / (1.0 + refine_beta * ov)
        return refined[(a, b)]

    while heap:
        dist, cnt, a, b = heapq.heappop(heap)
        if not (alive(a) and alive(b)):
            continue
        if refine is not None and margin > 0:
            group = [(dist, cnt, a, b)]
            while heap and heap[0][0] < dist + margin:
                e = heapq.heappop(heap)
                if alive(e[2]) and alive(e[3]):
                    group.append(e)
            scores = None
            if len(group) > 1:
                scores = [refine_value(e[2], e[3]) for e in group]
                k = min(range(len(group)), key=lambda i: (scores[i], i))
                for i, e in enumerate(group):
                    if i != k:
                        heapq.heappush(heap, e)
                dist, cnt, a, b = group[k]
            if trace:
                trace(group, scores)
        size_a, size_b = clusters[a]["size"], clusters[b]["size"]
        merged_sig = defaultdict(float)
        for cid, size in ((a, size_a), (b, size_b)):
            for key, mass in clusters[cid]["sig"].items():
                merged_sig[key] += size * mass
        merged_sig = cap_normalize(dict(merged_sig), profiles.s_max)
        clusters[a]["alive"] = False
        clusters[b]["alive"] = False
        new_id = next_id
        next_id += 1
        clusters[new_id] = {"members": clusters[a]["members"] | clusters[b]["members"],
                            "sig": merged_sig, "alive": True, "size": size_a + size_b}
        dendrogram.merges.append((id_map[a], id_map[b], max(dist, 0.0)))
        id_map[new_id] = len(nodes) + merges_done
        merges_done += 1
        live = {n for n in (neighbors[a] | neighbors[b]) - {a, b} if clusters.get(n, {}).get("alive")}
        neighbors[new_id] = live
        for other in sorted(live):
            neighbors[other].add(new_id)
            heapq.heappush(heap, (d_value(new_id, other), counter, new_id, other))
            counter += 1
    return dendrogram
