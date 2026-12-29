# Số chính của gói 1 đến 3 và biên Pareto trung bình 6 thuật toán: python3 -m experiments.q1_summary
from __future__ import annotations

import json

from bench import jobs
from experiments import q1_common as Q

COLS = ("onmi", "far", "fdp", "sec")


def dominated(y, pts, cols):
    better = lambda x: [(x[c] - y[c]) * (1 if c == "onmi" else -1) for c in cols]
    return any(min(d) >= 0 and max(d) > 0 for d in map(better, pts))


def average(P, pol):
    pts = {}
    for k in P:
        m, *rest = k.split("|")
        if m == Q.MAIN[0] and (rest == ["FT"] or rest[-1] == pol):
            pts["|".join(rest)] = {c: Q.mean(P["|".join([a] + rest)][c] for a in Q.MAIN) for c in COLS}
    return pts


def main():
    g = {k: json.loads((Q.OUT / (k + ".json")).read_text()) for k in ("g1", "g2", "g3")}
    out = {"status": "ok", "g1": {k: g["g1"][k] for k in ("scores", "far", "timing")}, "g2": {"agree": g["g2"]["agree"]}, "g3": {}}
    for pol in ("drop", "count"):
        pts = average(g["g2"]["points"], pol)
        rec = {"points": pts}
        for name, cols in (("bốn mục tiêu", COLS), ("không tính giây", COLS[:3]), ("chỉ ONMI và FAR", COLS[:2])):
            rec[name] = [k for k in pts if not dominated(pts[k], [v for q, v in pts.items() if q != k], cols)]
            print(pol, name, len(rec[name]), "FN:", [k for k in rec[name] if k.startswith("FN")], "FT:", "FT" in rec[name])
        out["g2"]["average_" + pol] = rec
    for k, v in g["g3"]["mean"].items():
        if k.endswith("|all") and "|uniform|" in k:
            out["g3"][k] = {c: v.get(c) for c in ("precision", "recall", "f1", "fp_other")}
    jobs.write_json(Q.OUT / "summary.json", out)


if __name__ == "__main__":
    main()
