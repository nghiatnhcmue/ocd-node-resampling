import networkx as nx
import numpy as np

import dotccm
from dotccm import competitive
from dotccm.ccm import CCM


def two_cliques():
    g = nx.disjoint_union(nx.complete_graph(8), nx.complete_graph(8))
    g.add_edges_from([(0, 8), (1, 9)])
    nx.set_edge_attributes(g, 1.0, "weight")
    return dotccm.canonical_graph(g)


def test_share_is_relative_to_the_best_community():
    g = two_cliques()
    model = CCM(g)
    member, share = competitive.shares(g, model, [set(range(8)), set(range(8, 16))])
    assert share.shape == member.shape
    assert np.allclose(share.max(1), 1.0)
    assert share[2, 1] < share[2, 0] and share[10, 0] < share[10, 1]


def test_members_are_never_added_and_threshold_is_monotone():
    g = two_cliques()
    model = CCM(g)
    member, share = competitive.shares(g, model, [set(range(8)), set(range(8, 16))])
    P = np.full(member.shape, 1e-6)
    low, high = competitive.accept(P, share, member, 0.5), competitive.accept(P, share, member, 3.0)
    assert not (low & member).any()
    assert not (high & ~low).any()


def test_share_bounds_the_score():
    P = np.array([[1e-4, 1.0]])
    s = competitive.scores(P, np.array([[0.5, 1.0]]))
    assert abs(s[0, 0] - 2.0) < 1e-9 and s[0, 1] == 0.0


def test_bh_adjusted_matches_bh_mask():
    from dotccm import cpoisson
    rng = np.random.default_rng(0)
    P = rng.random((40, 12)) ** 3
    member = rng.random((40, 12)) < 0.15
    A = competitive.bh_adjusted(P, member)
    assert (A[member] == 1.0).all()
    for q in (0.01, 0.05, 0.2):
        for i in range(len(P)):
            f = ~member[i]
            assert ((A[i, f] <= q) == cpoisson.bh_mask(P[i, f], q)).all()


def test_bh_rule_needs_more_evidence_with_more_communities():
    member = np.zeros((1, 2), dtype=bool)
    share = np.ones((1, 2))
    few = competitive.accept_bh(np.array([[1e-3, 1.0]]), share, member, 2.5)
    many = competitive.accept_bh(np.hstack([np.array([[1e-3]]), np.ones((1, 99))]), np.ones((1, 100)),
                                 np.zeros((1, 100), dtype=bool), 2.5)
    assert few[0, 0] and not many[0, 0]
