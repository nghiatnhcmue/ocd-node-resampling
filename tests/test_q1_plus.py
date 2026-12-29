# Kiểm thử gói 5, 6, 7
import settings

import numpy as np
import pytest

from bench import jobs
from experiments import q1_common as Q, q1_ext as X, q1_gate as G7, q1_scale as G6, q1_sens as G5


def test_he_so_cong():
    gate = [0.20, 0.27]  # δ̂ = 0,07
    assert G7.lam_of(("NR",), gate) == 0 and G7.lam_of(("JOINT",), gate) == 1
    assert G7.lam_of(("HARD", 0.06), gate) == 1 and G7.lam_of(("HARD", 0.08), gate) == 0
    assert G7.lam_of(("SOFT", (0.02, 0.12)), gate) == pytest.approx(0.5) and G7.lam_of(("SOFT", (0.0, 0.05)), gate) == 1
    assert G7.lam_of(("HARD", 0.02), None) == 0


def test_ap_cong():
    rec = {"gate": [0.1, 0.3], "cells": [[1, 0, 4.0, 0.2], [2, 0, 3.0, 3.0]],
           "folds": [{"size": 50, "kept": 1, "cells": [[7, 0, 2.0, 0.6], [8, 0, 1.0, 0.9]]}],
           "full": [{"size": 100, "kept": 0, "cells": []}, {"size": 100, "kept": 1, "cells": [[1, 0, 9.0, 9.0], [2, 0, 9.0, 9.0], [3, 0, 9.0, 9.0], [4, 0, 9.0, 9.0], [5, 0, 5.0, 5.0], [6, 0, 5.0, 5.0]]}]}
    # 50 đỉnh, α = 0,02: cho phép một đỉnh vượt ngưỡng
    assert G7.apply(rec, ("NR",)) == (2.0, [(1, 0), (2, 0)])
    assert G7.apply(rec, ("HARD", 0.1)) == (0.9, [(2, 0)])
    assert G7.apply(rec, ("HARD", 0.3)) == G7.apply(rec, ("NR",))
    # lượt đầu rỗng: "count" chia cho 200 đỉnh, "drop" chia cho 100; 4 đỉnh >= 9, 6 đỉnh >= 5
    fn = lambda alpha, policy: G7.apply(rec, ("FN", 2, alpha, policy))[0]
    assert fn(0.025, "count") == 9.0 and fn(0.03, "count") == Q.FLOOR
    assert fn(0.03, "drop") == Q.INF and fn(0.05, "drop") == 9.0 and fn(0.06, "drop") == Q.FLOOR


def test_so_luot_moi_ti_le():
    for K, take in G5.KS.items():
        assert take[0] == K and sum(take) >= 5 and all(t <= K for t in take)


def test_song_song_trung_tuan_tu(tmp_path, monkeypatch):
    monkeypatch.setattr(G6, "OUT", tmp_path)
    net = G6.datasets.list_networks("ego_tw")[0]["net_id"]
    import os
    old = os.sched_getaffinity(0)
    try:
        for impl in ("fast", "paper"):
            for mode in ("seq", "par5", "par2"):
                G6.run_time(impl, mode, "ego_tw", net, "clusterone")
    finally:
        os.sched_setaffinity(0, old)
    r = {(i, m): jobs.read_ok(G6.path(i, m, "ego_tw", "clusterone", net).with_suffix(".part")) for i in ("fast", "paper") for m in ("seq", "par5", "par2")}
    assert r["fast", "seq"]["threshold"] == r["fast", "par5"]["threshold"] == r["fast", "par2"]["threshold"]
    assert r["fast", "seq"]["adds"] == r["fast", "par5"]["adds"] and len(r["fast", "seq"]["adds"]) == r["paper", "par5"]["adds"]
    a, b = r["fast", "seq"]["threshold"], r["paper", "par5"]["threshold"]
    assert (a is None and b is None) or abs(a - b) < 1e-6


def test_do_bo_nho():
    import subprocess, sys, time
    p = subprocess.Popen([sys.executable, "-c", "x = bytearray(b'1') * 200_000_000\nimport time; time.sleep(5)"])
    try:
        time.sleep(1.5)
        assert 190 < G6.pss_mb(p.pid) < 260
    finally:
        p.kill()
        p.wait()
