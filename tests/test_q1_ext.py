# Kiểm thử phần dùng chung của gói 4 đến 7 (experiments/q1_ext.py)
import settings  # phải nạp trước numpy

import shutil

import networkx as nx
import numpy as np
import pytest

from bench import jobs
from experiments import explore_final as FN, q1_common as Q, q1_ext as X
from tests.test_q1 import small


def test_diem_trung_q2():
    from experiments import q2_supplement as Q2
    g, cover = small(n=80)
    keys = ("C", "JOINT", "PRAW_C", "BH_ONLY", "COMP_ONLY", "FRAC_C", "LFM")
    a, b = X.score(g, cover, keys=keys), Q2.ext_scores(g, cover)
    for k in keys:
        assert np.array_equal(np.isfinite(a[k]), np.isfinite(b[k])), k
        ok = np.isfinite(a[k])
        assert np.allclose(a[k][ok], b[k][ok], atol=1e-7), k
    mask = np.arange(len(g)) % 3 == 0
    c = X.score(g, cover, mask, keys)
    for k in keys:
        assert np.allclose(np.where(np.isfinite(c[k][mask]), c[k][mask], -9), np.where(np.isfinite(a[k][mask]), a[k][mask], -9), atol=1e-9), k
        assert not np.isfinite(c[k][~mask]).any()


def test_ti_phan_em():
    from dotccm import competitive
    from dotccm.ccm import CCM
    g, cover = small(n=80)
    kept = [set(c) for c in cover]
    model = CCM(g)
    s = X.shares(g, model, kept, np.ones(len(g), dtype=bool), tuple(X.EM))
    assert np.allclose(s["E60"], competitive.shares(g, model, kept)[1], atol=1e-12)
    # hàm hợp lý lõm theo tỉ lệ trộn: khởi tạo khác nhau phải tới cùng nghiệm khi chạy đủ lâu
    assert np.abs(s["E200"] - s["E60"]).max() < np.abs(s["E5"] - s["E60"]).max()


# hai tam giác nối bằng một cạnh nặng: đỉnh 2 và 3 có 1/3 số cạnh và 4/6 trọng số đi ra ngoài
def test_mixing_tinh_tay():
    g = nx.Graph()
    g.add_weighted_edges_from([(0, 1, 1), (0, 2, 1), (1, 2, 1), (3, 4, 1), (3, 5, 1), (4, 5, 1), (2, 3, 4)])
    t, w = X.mixing(g, [{0, 1, 2}, {3, 4, 5}])
    assert t == pytest.approx(2 * (1 / 3) / 6) and w == pytest.approx(2 * (4 / 6) / 6)
    assert X.mixing(g, [set(range(6))]) is None  # cộng đồng quá n/2 không được xét


def test_nguong_va_them():
    run = {"size": 100, "kept": 2, "cells": [[1, 0, 3.0, 1.0], [1, 1, 2.0, 2.0], [2, 0, 1.0, 0.0], [3, 0, 0.8, 0.8]]}
    assert sorted(X.tops(run)) == [0.8, 1.0, 3.0] and sorted(X.tops(run, 1.0)) == [0.0, 0.8, 2.0]
    # 100 đỉnh, α = 0,02: cho phép 2 đỉnh vượt, đỉnh thứ ba có điểm 0,8 nên ngưỡng là 1,0
    assert X.threshold([run]) == 1.0 and X.threshold([run], alpha=0.01) == 3.0 and X.threshold([run], alpha=0.05) == Q.FLOOR
    assert X.threshold([dict(run, kept=0, cells=[])]) == Q.INF
    assert X.adds(run["cells"], 1.0) == [(1, 0), (1, 1), (2, 0)] and X.adds(run["cells"], 1.5, 1.0) == [(1, 1)] and X.adds(run["cells"], Q.INF) == []


# mỗi cặp có đầu trong phần được rút lại, cạnh ngoài phần giữ nguyên; các phần rời nhau và phủ hết
def test_phan():
    g, _ = small(n=60)
    nodes, seen = sorted(g), np.zeros(60, dtype=int)
    for mask, h in X.parts(g, 3, [51000, 3, 0, 0]):
        seen += mask
        out = {nodes[i] for i in np.nonzero(~mask)[0]}
        old = {(u, v): w for u, v, w in g.subgraph(out).edges(data="weight")}
        new = {(u, v): w for u, v, w in h.subgraph(out).edges(data="weight")}
        assert {frozenset(k): v for k, v in old.items()} == {frozenset(k): v for k, v in new.items()}
    assert (seen == 1).all()


@pytest.mark.parametrize("method", ("infomap", "clusterone"))
def test_tai_tao_nr_e34(method):
    if method == "clusterone" and not shutil.which(str(settings.JAVA)):
        pytest.skip("ClusterONE cần java")
    settings.preload_native_libs()
    net = Q.nets()[0]
    ref = jobs.read_ok(FN.path("net", Q.DS, method, net))
    g = FN.graph_of("net", Q.DS, net)[0]
    runs = [X.rerun(h, method, mask) for mask, h in X.parts(g)]
    t = X.threshold(runs)
    assert t == pytest.approx(ref["thresholds"]["D"], abs=1e-6)
    cover = [set(c) for c in ref["cover"]]
    old = {(u, j) for u, j, v in ref["cells"]["raw"] if v >= ref["thresholds"]["D"]}
    assert set(X.adds(X.pairs(X.score(g, cover, keys=("C", "JOINT"))), t)) == old
