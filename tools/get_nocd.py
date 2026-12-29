# Chuyển các mạng có nhãn cộng đồng chồng lấn đã công bố của Shchur & Günnemann (2019), kho
# github.com/shchur/overlapping-community-detection (MIT), sang dạng của bench/datasets.py. Không đổi cạnh hay nhãn:
# chỉ bỏ đỉnh cô lập và đánh số lại 0..n-1 (các thuật toán nền cần chỉ số liên tiếp).
#   python3 tools/get_nocd.py <thư mục chứa .npz đã tải> <bộ: nocd_fb | nocd_mag>
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/shchur/overlapping-community-detection"
SETS = {
    "nocd_fb": ("data/facebook_ego", ["fb_0", "fb_107", "fb_1684", "fb_1912", "fb_3437", "fb_348", "fb_3980", "fb_414",
                                      "fb_686", "fb_698"]),
    "nocd_mag": ("data", ["mag_eng", "mag_cs"]),
}
COMMIT = "master"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# chỉ đọc mảng số (allow_pickle=False); các mảng object của tệp (tên, metadata) không được nạp
def csr(z, name):
    data, ind, ptr, shape = (z["%s.%s" % (name, k)] for k in ("data", "indices", "indptr", "shape"))
    rows = np.repeat(np.arange(int(shape[0])), np.diff(ptr))
    return rows, ind.astype(int), data.astype(float), tuple(int(x) for x in shape)


def convert(path):
    z = np.load(path, allow_pickle=False)
    r, c, w, (n, n2) = csr(z, "adj_matrix")
    assert n == n2
    loops = int((r == c).sum())
    pairs = {}
    for u, v, x in zip(r, c, w):
        if u != v:
            pairs.setdefault((min(u, v), max(u, v)), set()).add(float(x))
    directed = set(zip(r.tolist(), c.tolist()))
    asym = sum(1 for u, v in directed if u != v and (v, u) not in directed)
    weights = {x for s in pairs.values() for x in s}
    assert all(len(s) == 1 for s in pairs.values()), "trọng số hai chiều khác nhau"
    used = sorted({u for e in pairs for u in e})
    new = {u: i for i, u in enumerate(used)}
    lr, lc, _, (ln, k) = csr(z, "labels")
    assert ln == n
    groups = [sorted(new[u] for u in lr[lc == j] if u in new) for j in range(k)]
    lost = sum(1 for u in lr if u not in new)
    truth = [g for g in groups if g]
    edges = sorted((new[u], new[v], next(iter(s))) for (u, v), s in pairs.items())
    labelled = len({u for g in truth for u in g})
    info = {"n_file": n, "n": len(used), "m": len(edges), "isolated_dropped": n - len(used), "self_loops_dropped": loops,
            "weights": sorted(weights), "K_file": k, "K": len(truth), "empty_communities_dropped": k - len(truth),
            "labelled": labelled, "label_entries_on_isolated_dropped": lost,
            "overlapping": int((np.bincount([u for g in truth for u in g], minlength=len(used)) > 1).sum()),
            "asymmetric_entries": asym, "sizes": sorted(len(g) for g in truth)}
    return edges, truth, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("set", choices=sorted(SETS))
    a = ap.parse_args()
    sub, names = SETS[a.set]
    out = ROOT / "data_extra" / a.set
    out.mkdir(parents=True, exist_ok=True)
    nets = []
    for name in names:
        p = Path(a.src) / ("%s.npz" % name)
        edges, truth, info = convert(p)
        (out / ("%s.tsv" % name)).write_text("".join("%d\t%d\t%s\n" % (u, v, repr(w) if w != 1.0 else "1") for u, v, w in edges))
        (out / ("%s_gt.json" % name)).write_text(json.dumps(truth))
        nets.append(dict(stem=name, source="%s/blob/%s/%s/%s.npz" % (REPO, COMMIT, sub, name), sha256_npz=sha(p), **info))
        print(name, {k: v for k, v in info.items() if k != "sizes"})
    man = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "set": a.set, "kind": "real",
           "source": REPO, "license": "MIT (Copyright (c) 2019 Oleksandr Shchur)",
           "citation": "Shchur O, Günnemann S (2019) Overlapping community detection with graph neural networks. "
                       "Deep Learning on Graphs Workshop, KDD",
           "conversion": "tools/get_nocd.py: upper triangle of adj_matrix, self-loops and isolated nodes dropped, "
                         "nodes renumbered 0..n-1 in original order; communities = columns of labels restricted to kept "
                         "nodes, empty ones dropped",
           "networks": nets}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
