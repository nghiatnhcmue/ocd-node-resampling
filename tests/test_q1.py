import settings as S  # noqa: F401  (đặt số luồng trước numpy)

import networkx as nx
import numpy as np
import pytest

from experiments import explore_b as EB, explore_calib as CAL, explore_final as FN, explore_post as P
from experiments import q1_common as Q, q1_fn_nr as G2, q1_inject as G3


def small(seed=1, n=60):
    import dotccm
    rng = np.random.default_rng(seed)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for u in range(n):
        for v in range(u):
            if rng.random() < (0.5 if u // 15 == v // 15 else 0.05):
                g.add_edge(u, v, weight=float(rng.gamma(2.0, 0.5)))
    return dotccm.canonical_graph(g), [set(range(i, min(n, i + 17))) for i in range(0, n, 15)]


def test_fast_scores_khop_all_scores():
    g, cover = small()
    a, b = P.all_scores(g, cover), Q.fast_scores(g, cover, extras=True)
    assert a["keep"] == b["keep"] and a["nodes"] == b["nodes"]
    for k in ("C", "PRAW_C", "FRAC_C", "LFM"):
        assert np.array_equal(np.isfinite(a[k]), np.isfinite(b[k]))
        ok = np.isfinite(a[k]) & (a["PRAW_C"] < 9)
        assert np.abs(a[k][ok] - b[k][ok]).max(initial=0) < 1e-7
    mask = np.arange(len(g)) % 5 == 0
    c = Q.fast_scores(g, cover, rows=mask)
    assert np.allclose(c["C"][mask], b["C"][mask], atol=1e-9) and np.isneginf(c["C"][~mask]).all()


def test_fast_tails_xac_suat_bang_1():
    from dotccm import cpoisson
    law = cpoisson.XiLaw(0.4)
    ps = [np.array([0.2, 1.0]), np.array([0.3, 0.1, 0.05]), np.array([0.5])]
    fs = [np.array([1.0, 0.5]), np.array([1.2, 0.8, 2.0]), np.array([0.7])]
    ts = [0.8, 1.5, 0.0]
    assert np.allclose(Q.fast_tails(ts, ps, fs, law), cpoisson.cp_tails(ts, ps, fs, law), rtol=0, atol=1e-12)


@pytest.mark.parametrize("alpha", [0.01, 0.02, 0.05])
def test_nguong_khop_ma_cu(alpha):
    rng = np.random.default_rng(3)
    part = rng.permutation(200) % 5
    top = np.where(rng.random(200) < 0.2, rng.exponential(0.8, 200), -np.inf)
    for kept in ([3] * 5, [3, 0, 2, 1, 0], [0] * 5):
        runs = [{"size": 40, "kept": kept[f], "tops": [v for v in top[part == f] if v >= Q.KEEP]} for f in range(5)]
        x = np.where(np.isin(part, [f for f in range(5) if not kept[f]]), -np.inf, top)
        assert Q.threshold(runs, alpha, "drop") == FN.threshold(x, part, kept, Q.FLOOR, alpha)
    tops = [v for r in runs for v in r["tops"]]
    assert Q.cut(tops, 200, alpha) == EB.cut(tops, 200, alpha)


def test_luot_rong():
    full, empty = {"size": 100, "kept": 4, "tops": [0.6, 0.7, 0.9]}, {"size": 100, "kept": 0, "tops": []}
    assert Q.threshold([full, empty], 0.02, "drop") == 0.7
    assert Q.threshold([full, empty], 0.02, "count") == 0.5
    assert Q.threshold([empty], 0.02, "drop") == Q.INF and Q.threshold([empty], 0.02, "count") == 0.5


def test_pareto():
    p = {"a": dict(onmi=0.9, far=0.02, fdp=0.1, sec=5), "b": dict(onmi=0.8, far=0.02, fdp=0.1, sec=5), "c": dict(onmi=0.7, far=0.01, fdp=0.1, sec=5)}
    assert G2.pareto(p) == {"a", "c"}


TRUTH = [{1, 2, 3, 4}, {3, 4, 5, 6}, {4, 6, 7, 8}]


def test_che_muc_thuoc():
    over = G3.overlap_nodes(TRUTH)
    assert over == {3, 4, 6}
    pool = [(u, j) for j, c in enumerate(TRUTH) for u in c if u in over]
    assert len(pool) == 7
    rng = np.random.default_rng(0)
    assert G3.hide(pool, 0.0, "uniform", rng) == set()
    for mech in G3.MECHS:
        for r in (0.1, 0.3, 0.5, 1.0):
            h = G3.hide(pool, r, mech, rng)
            assert h <= set(pool)
            base = G3.remove(TRUTH, h)
            assert Q.with_adds(base, h) == TRUTH
            st = G3.strata(base, h)
            assert set(st) == {u for u, _ in h}
            if mech == "one":
                assert set(st.values()) <= {"overlap"} and len(h) == len(st)
            if mech == "all":
                assert set(st.values()) <= {"unassigned"}


def test_cham_khoi_phuc():
    hidden = {(3, 0), (3, 1), (4, 2)}
    base = G3.remove(TRUTH, hidden)
    st = G3.strata(base, hidden)
    assert st == {3: "unassigned", 4: "overlap"}
    gr = G3.grade([(3, 0), (3, 2), (4, 2), (1, 1)], hidden, st, lambda u, j: False)
    assert gr["hidden"] == {"unassigned": 2, "overlap": 1} and gr["tp"] == {"unassigned": 1, "overlap": 1}
    assert gr["fp"] == {"unassigned": 1, "overlap": 0, "other": 1}
    a = G3.prf(gr, "all")
    assert a["precision"] == 0.5 and a["recall"] == pytest.approx(2 / 3) and a["f1"] == pytest.approx(4 / 7)
    assert G3.prf(gr, "unassigned")["f1"] == 0.5 and G3.prf(gr, "overlap")["f1"] == 1.0
    assert G3.prf(G3.grade([], set(), {}, None), "all") is None


def test_phan_rut_lai_khop_e34():
    g, _ = small(n=40)
    from experiments import explore_fold as FO
    rng = np.random.default_rng(FO.SEED)
    part = rng.permutation(len(g)) % FO.FOLDS
    for f, (mask, h) in enumerate(Q.fold_graphs(g)):
        assert np.array_equal(mask, part == f)
        assert sorted(h.edges(data="weight")) == sorted(FO.redraw(g, part == f, rng).edges(data="weight"))
    assert CAL.CAL_SEEDS[0] == 31001


# Infomap có thể gộp cả đồ thị thành một cộng đồng: không cộng đồng nào có cỡ 2..n/2 thì không cách nào thêm
def test_phu_mot_cong_dong():
    g, _ = small()
    cover, hidden = [set(g) - {0, 1}], {(0, 0), (1, 0)}
    th = {k: 0.5 for k in ("NR", "FN", "RAWP", "FRAC")}
    rec = G3.record(g, cover, hidden, th, lambda u, j: False, mech="uniform", rate=0.1, seed=0)
    assert set(rec["grade"]) == set(G3.RULES)
    assert all(rec["grade"][r]["tp"] == {"unassigned": 0, "overlap": 0} for r in G3.RULES if r != "CAS")
    assert rec["grade"]["NR"]["hidden"] == {"unassigned": 2, "overlap": 0}


# nhiều mạng kém ít, vài mạng hơn nhiều: trung bình dương nhưng thứ hạng âm thì không được ghi "hơn"
def test_trai_chieu():
    y = {i: 0.0 for i in range(60)}
    x = {i: -0.01 - i * 1e-5 for i in range(55)} | {i: 1.0 for i in range(55, 60)}
    r = Q.family({"a": Q.pair(x, y)})["a"]
    assert r["diff"] > 0 > r["rank"] and r["p_bh"] < 0.05 and r["class"] == "trái chiều"
    assert Q.family({"a": Q.pair({i: 1.0 + i for i in y}, y)})["a"]["class"] == "hơn"
