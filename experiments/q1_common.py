# Phần dùng chung của gói Q1 (kế hoạch: results/q1/PLAN_G1.md, PLAN_G2.md, PLAN_G3.md).
from __future__ import annotations

import settings as S  # phải nạp trước numpy: settings đặt số luồng BLAS/OpenMP = 1

import csv
import statistics

import numpy as np
from scipy.stats import rankdata

from bench import datasets, jobs, stats
from experiments import explore_calib as CAL, explore_final as FN, explore_fold as FO, explore_layer as L, explore_post as P

OUT = S.RESULTS / "q1"
DS = "fresh3"
MAIN = FN.MAIN
KINDS = FN.KINDS
FLOOR = CAL.T_MIN
KEEP = 0.3
Q = 0.05
INF = float("inf")
METRICS = ("onmi", "omega", "onf1", "f1")
LABEL = {"onmi": "ONMI", "omega": "Omega", "onf1": "ONF1", "f1": "Avg F1"}
TIME_LIMIT = 43200


def nets(ds=DS):
    return [d["net_id"] for d in datasets.list_networks(ds)]


# 100 mạng gốc và 62 đồ thị null của E34, cùng seed
def graphs(ds=DS, kinds=("net",) + KINDS):
    return [(k, n) for k in kinds for n in (nets(ds) if k == "net" else FN.extra_nets(ds, k))]


def regime(ds=DS):
    return {d["net_id"]: (float(d["mu"]), float(d["mu_w"])) for d in datasets.list_networks(ds)}


# như dotccm.cpoisson.cp_tails với luật gamma. F(t*k/(grid*f)) là hàm trơn của log(t/f) với mỗi k, nên nội suy Lagrange 6 điểm từ
# một bảng thay cho gọi gammainc ở từng ô; phần còn lại giữ nguyên. Cặp có p = 1 hoặc luật khác thì gọi bản gốc.
def fast_tails(ts, ps, fs, law, grid=400, chunk=4000):
    from dotccm import cpoisson
    from scipy.sparse import csr_matrix
    from scipy.special import gammainc
    ts = np.asarray(ts, dtype=float)
    out = np.ones(len(ts))
    plain = law.sample is None and law.kappa > 0
    use = np.array([plain and t > 0 and len(p) > 0 and p.max() < 1.0 for t, p in zip(ts, ps)], dtype=bool)
    rest = np.nonzero(~use & (ts > 0))[0]
    if len(rest):
        out[rest] = cpoisson.cp_tails(ts[rest], [ps[i] for i in rest], [fs[i] for i in rest], law, grid)
    pick = np.nonzero(use)[0]
    if not len(pick):
        return out
    size = np.array([len(ps[i]) for i in pick])
    row = np.repeat(np.arange(len(pick)), size)
    lam = -np.log1p(-np.concatenate([ps[i] for i in pick]))
    rate = np.bincount(row, lam, len(pick))
    a = np.log(ts[pick][row] / (grid * law.kappa * np.concatenate([fs[i] for i in pick])))
    h = min(0.01, law.kappa ** 0.5 / 100)
    z0 = a.min() - 3 * h
    z = z0 + h * np.arange(int(np.ceil((a.max() - z0) / h)) + 4)
    R = gammainc(1.0 / law.kappa, np.exp(z)[:, None] * np.arange(1, grid)[None, :])
    x = (a - z0) / h
    i = np.floor(x).astype(int)
    x -= i
    at = np.arange(-2, 4)
    W = np.ones((len(a), 6))
    for m in range(6):
        for o in range(6):
            if o != m:
                W[:, m] *= (x - at[o]) / (at[m] - at[o])
    W *= (lam / rate[row])[:, None]
    M = csr_matrix((W.ravel(), (i[:, None] + at[None, :]).ravel(), 6 * np.r_[0, np.cumsum(size)]), shape=(len(pick), len(z)))
    for b in range(0, len(pick), chunk):
        sl = slice(b, min(b + chunk, len(pick)))
        pmf = np.zeros((sl.stop - sl.start, grid))
        pmf[:, 1:] = np.diff(M[sl] @ R, axis=1, prepend=0.0)
        big = rate[sl] > cpoisson.MAX_RATE
        g = cpoisson._panjer(np.where(big, 0.0, rate[sl]), pmf)
        tail = np.minimum(1.0, np.maximum(1.0 - g.sum(axis=1), 0.0) + cpoisson.EPS)
        tail[big] = 1.0
        out[pick[sl]] = tail
    return out


# như explore_post.all_scores (C, PRAW_C, FRAC_C, LFM) nhưng chỉ tính p ở các ô được dùng: u thuộc rows, u không thuộc C.
# rows: mặt nạ các hàng cần (None: mọi hàng); hàng khác nhận -inf. BH và tỉ phần tính theo từng đỉnh nên không đổi.
def fast_scores(g, cover, rows=None, extras=False):
    from dotccm import competitive, cpoisson
    from dotccm.ccm import CCM
    from experiments import q2_supplement as Q2
    n = g.number_of_nodes()
    keep = [j for j, c in enumerate(cover) if 2 <= len(c) <= n / 2]
    if not keep:
        return None
    kept = [set(cover[j]) for j in keep]
    mask = np.ones(n, dtype=bool) if rows is None else rows
    model = CCM(g)
    law = cpoisson.make_law(g, model, "gamma")
    T, _, member = cpoisson.pair_stats(g, kept, model)
    core = [np.array(sorted(model.idx[v] for v in c), dtype=int) for c in kept]
    r, c = np.nonzero((T > 0) & mask[:, None] & ~member)
    ok = (model.s[r] > 0) & (model.sT > 0)
    r, c = r[ok], c[ok]
    Pw = np.ones(T.shape)
    if len(r):
        par = [cpoisson._pair_params(model, i, core[j]) for i, j in zip(r, c)]
        Pw[r, c] = fast_tails(T[r, c], [a for a, _ in par], [b for _, b in par], law)
    share = Q2.shares_rows(g, model, kept, mask)
    idx = np.nonzero(mask)[0]
    off = lambda x: np.where(member | ~mask[:, None], -np.inf, x)
    C = np.full(T.shape, -np.inf)
    C[idx] = competitive.scores(competitive.bh_adjusted(Pw[idx], member[idx]), share[idx])
    out = {"keep": keep, "nodes": [int(u) for u in model.nodes], "n": n, "C": off(C)}
    if extras:
        s = model.s[:, None]
        frac = np.divide(T, s, out=np.zeros_like(T), where=s > 0)
        out["PRAW_C"] = off(-np.log10(np.maximum(Pw, competitive.P_FLOOR)))
        out["FRAC_C"] = off(frac)
        out["FRAC_ALL"] = frac
        M = member.astype(float)
        kin, vol = (T * M).sum(0), (s * M).sum(0)
        gain = ((kin[None, :] + 2 * T) * vol[None, :] > kin[None, :] * (vol[None, :] + s)) & (T > 0)
        out["LFM"] = off(np.where(gain, 1.0, -np.inf))
    return out


# ngưỡng nhỏ nhất >= floor để số điểm >= ngưỡng không quá alpha × total
def cut(tops, total, alpha, floor=FLOOR):
    x = np.sort(np.asarray(tops, dtype=float))
    if not total:
        return INF
    for c in [floor] + [float(v) for v in np.unique(x) if v > floor]:
        if (len(x) - np.searchsorted(x, c, "left")) / total <= alpha:
            return c
    return INF


# runs: danh sách {"size", "kept", "tops"}. Lượt rỗng là lượt không trả về cộng đồng nào được xét.
# drop: bỏ lượt rỗng, mọi lượt đều rỗng thì không thêm gì (NR của E34); count: lượt rỗng tính là không vượt (FN của E22)
def threshold(runs, alpha, policy, floor=FLOOR):
    use = [r for r in runs if r["kept"] > 0] if policy == "drop" else list(runs)
    return cut([v for r in use for v in r["tops"]], sum(r["size"] for r in use), alpha, floor)


def tops_of(sc, mask=None):
    if sc is None:
        return []
    top = sc["C"].max(1) if mask is None else sc["C"].max(1)[mask]
    return [float(v) for v in top if v >= KEEP]


# các đồ thị phần của một lần chia; p = 0 là đúng 5 phần của NR trong E34
def fold_graphs(g, p=0):
    rng = np.random.default_rng(FO.SEED + p)
    part = rng.permutation(g.number_of_nodes()) % FO.FOLDS
    for f in range(FO.FOLDS):
        yield part == f, FO.redraw(g, part == f, rng)


def adds_at(sc, t, key="C"):
    if sc is None or not np.isfinite(t):
        return []
    return [(sc["nodes"][i], sc["keep"][j]) for i, j in zip(*np.nonzero(sc[key] >= t))]


def with_adds(cover, adds):
    out = [set(c) for c in cover]
    for u, j in adds:
        out[j].add(u)
    return out


def fin(x):
    return float(x) if np.isfinite(x) else None


def unfin(x):
    return INF if x is None else float(x)


# ---------------------------------------------------------------- bảng và kiểm định
def write_csv(path, rows):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(x):
    return L._num(x)


def f(x, nd=4):
    return "-" if x is None or not np.isfinite(x) else "%.*f" % (nd, x)


def mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return statistics.mean(xs) if xs else None


# x, y: {mạng: giá trị}; bỏ mạng thiếu một bên hoặc không xác định (ONF1 của mạng không chồng lấn)
def pair(x, y):
    keys = [k for k in x if k in y and x[k] is not None and y[k] is not None]
    if not keys:
        return None
    res = stats.paired({k: [(x[k], y[k])] for k in keys})
    d = np.array([x[k] - y[k] for k in keys])
    res["ci"] = L.boot_ci(list(d))
    d = d[d != 0]
    rank = rankdata(np.abs(d))
    res["rank"] = float((rank[d > 0].sum() - rank[d < 0].sum()) / rank.sum()) if len(d) else 0.0
    return res


# BH trong một họ. Wilcoxon xét thứ hạng: khi có ý nghĩa mà dấu theo thứ hạng (rank) ngược dấu hiệu trung bình thì ghi "trái chiều", không kết luận hơn kém
def family(res):
    ok = [k for k, v in res.items() if v]
    for k, p in zip(ok, L.bh([res[k]["p"] for k in ok])):
        v = res[k]
        v["p_bh"] = p
        v["class"] = "không khác" if p > Q or not v["diff"] else "trái chiều" if v["diff"] * v["rank"] <= 0 else "hơn" if v["diff"] > 0 else "kém"
    return res


HEAD = ["so sánh", "hiệu", "CI 95%", "hơn/kém/bằng", "p", "p_BH", "kết luận", "mạng"]


def test_table(res, first=("nhóm",)):
    rows = []
    for k, v in res.items():
        k = k if isinstance(k, tuple) else (k,)
        rows.append(list(k) + (["-"] * 7 if not v else [
            "%+.4f" % v["diff"], "[%+.4f; %+.4f]" % v["ci"], "%d/%d/%d" % (v["win"], v["lose"], v["tie"]), stats.fp(v["p"]),
            stats.fp(v["p_bh"]), v["class"], v["n"]]))
    return L._table(list(first) + HEAD, rows)


table = L._table


def load_scores_e34():
    return FN.load(DS)
