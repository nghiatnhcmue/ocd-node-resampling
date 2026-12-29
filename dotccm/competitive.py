from __future__ import annotations

import numpy as np

# Pha II cạnh tranh: điểm của cặp (u, C) là -log10 p (compound Poisson, u với lõi của C) nhân với tỉ phần của C so với
# cộng đồng mạnh nhất của u. Tỉ phần lấy từ EM theo từng đỉnh trên trọng số cạnh, có hiệu chỉnh bậc. Không cần nhãn.
EM_STEPS = 60
P_FLOOR = 1e-50


def membership(model, cover):
    M = np.zeros((len(model.nodes), len(cover)), dtype=bool)
    for c, com in enumerate(cover):
        for u in com:
            M[model.idx[u], c] = True
    return M


def _em(Q, w, steps=EM_STEPS):
    pi = np.full(Q.shape[1], 1.0 / Q.shape[1])
    for _ in range(steps):
        z = Q * pi
        z /= z.sum(1, keepdims=True)
        pi = (z * w[:, None]).sum(0) / w.sum()
    return pi


def shares(graph, model, cover):
    member = membership(model, cover)
    d = model.d
    vol = member.T.astype(float) @ d
    adj = {}
    for u, v, w in graph.edges(data="weight"):
        i, j = model.idx[u], model.idx[v]
        if i != j:
            adj.setdefault(i, []).append((j, float(w)))
            adj.setdefault(j, []).append((i, float(w)))
    PI = np.zeros(member.shape)
    for u, nbrs in adj.items():
        js = np.array([j for j, _ in nbrs])
        w = np.array([x for _, x in nbrs])
        w = w / w.mean()
        cs = np.nonzero(member[js].any(0) | member[u])[0]
        if not len(cs):
            continue
        den = np.maximum(vol[cs] - np.where(member[u, cs], d[u], 0.0), 1e-9)
        background = (d[js] / d.sum())[:, None]
        Q = np.hstack([background, member[js][:, cs] * d[js][:, None] / den])
        PI[u, cs] = _em(Q, w)[1:]
    return member, PI / np.maximum(PI.max(1, keepdims=True), 1e-12)


def scores(P, share):
    return -np.log10(np.maximum(P, P_FLOOR)) * share


def accept(P, share, member, threshold):
    return (scores(P, share) >= threshold) & ~member


# BH hiệu chỉnh theo từng đỉnh, trên các cộng đồng chưa chứa đỉnh đó; ô thành viên giữ giá trị 1
def bh_adjusted(P, member):
    out = np.ones(P.shape)
    for i in range(len(P)):
        f = np.nonzero(~member[i])[0]
        if not len(f):
            continue
        p = P[i, f]
        o = np.argsort(p, kind="stable")
        a = p[o] * len(f) / np.arange(1, len(f) + 1)
        out[i, f[o]] = np.minimum(np.minimum.accumulate(a[::-1])[::-1], 1.0)
    return out


# E10: -log10 của p đã hiệu chỉnh BH nhân tỉ phần; ngưỡng tự tăng theo số cộng đồng
def accept_bh(P, share, member, threshold):
    return (scores(bh_adjusted(P, member), share) >= threshold) & ~member
