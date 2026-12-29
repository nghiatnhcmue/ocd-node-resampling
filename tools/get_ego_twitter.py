# Chuyển các mạng ego Twitter đã công bố (McAuley & Leskovec 2012; snap.stanford.edu/data/ego-Twitter.html) sang dạng của
# bench/datasets.py. Cạnh "a theo dõi b" thành cạnh vô hướng không trọng số; nhãn = các vòng (circle) có từ 3 đỉnh trong mạng.
# Không thêm đỉnh ego. Chọn mạng: n >= 100, ít nhất 3 vòng; lấy ngẫu nhiên 100 mạng bằng random.Random("ego-twitter").
#   python3 -I tools/get_ego_twitter.py <twitter.tar.gz> <thư mục ra>
from __future__ import annotations

import hashlib
import json
import random
import sys
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MIN_N, MIN_CIRCLES, MIN_SIZE, SAMPLE = 100, 3, 3, 100


def read(path):
    edges, circles = {}, {}
    with tarfile.open(path) as t:
        for m in t:
            if not m.isfile():
                continue
            ego, _, ext = m.name.rsplit("/", 1)[-1].partition(".")
            if ext in ("edges", "circles"):
                (edges if ext == "edges" else circles)[ego] = t.extractfile(m).read().decode()
    return edges, circles


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    edges, circles = read(src)
    ok = {}
    for ego in sorted(edges, key=int):
        arcs = {tuple(x.split()) for x in edges[ego].splitlines() if x.strip()}
        und = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in arcs if a != b}
        nodes = sorted({u for e in und for u in e})
        new = {u: i for i, u in enumerate(nodes)}
        groups = [sorted({new[int(u)] for u in x.split()[1:] if int(u) in new}) for x in circles.get(ego, "").splitlines() if x.strip()]
        kept = [g for g in groups if len(g) >= MIN_SIZE]
        if len(nodes) >= MIN_N and len(kept) >= MIN_CIRCLES:
            ok[ego] = (sorted((new[a], new[b]) for a, b in und), kept, len(nodes), len(arcs), len(groups) - len(kept))
    pick = sorted(random.Random("ego-twitter").sample(sorted(ok, key=int), SAMPLE), key=int)
    out.mkdir(parents=True, exist_ok=False)
    nets = []
    for i, ego in enumerate(pick):
        e, truth, n, arcs, small = ok[ego]
        s = "tw_%03d" % i
        (out / (s + ".tsv")).write_text("".join("%d\t%d\t1\n" % x for x in e))
        (out / (s + "_gt.json")).write_text(json.dumps(truth))
        c = Counter(u for g in truth for u in g)
        nets.append({"stem": s, "source_file": "%s.edges" % ego, "n": n, "m": len(e), "arcs": arcs, "K": len(truth), "small_circles_dropped": small,
                     "labelled": len(c), "overlapping": sum(v > 1 for v in c.values())})
    (out / "MANIFEST.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "set": "ego_tw", "kind": "real",
        "source": "https://snap.stanford.edu/data/twitter.tar.gz", "sha256_archive": hashlib.sha256(src.read_bytes()).hexdigest(),
        "citation": "McAuley J, Leskovec J (2012) Learning to discover social circles in ego networks. NIPS",
        "conversion": "tools/get_ego_twitter.py: direction dropped, self-loops dropped, ego node not added, circles with fewer than 3 "
                      "nodes in the graph dropped", "eligible": len(ok), "networks": nets}, indent=1, ensure_ascii=False))
    print(len(edges), "mạng ego;", len(ok), "đủ điều kiện; lấy", len(nets), "; n %d-%d" % (min(x["n"] for x in nets), max(x["n"] for x in nets)),
          "; có chồng lấn", sum(x["overlapping"] > 0 for x in nets), "; phủ nhãn", sum(x["labelled"] / x["n"] for x in nets) / len(nets))


if __name__ == "__main__":
    main()
