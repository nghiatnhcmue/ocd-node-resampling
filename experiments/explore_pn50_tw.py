# E36 (results/explore/PLAN_E36.md): null một phần 50% trên ego_tw, dùng nguyên mã của E34.
#   python3 -m experiments.explore_pn50_tw run
#   python3 -m experiments.explore_pn50_tw report     ghi results/explore/E36.md
from __future__ import annotations

import random
import statistics
import sys

import settings as S
from bench import datasets, jobs
from experiments import explore_final as E, explore_layer as L

DS, KIND = "ego_tw", "pn0.5"


def nets():
    return sorted(random.Random("e34-%s" % KIND).sample([d["net_id"] for d in datasets.list_networks(DS)], 25))


def run():
    todo = [(KIND, DS, n, m) for n in nets() for m in E.MAIN if not jobs.read_ok(E.path(KIND, DS, m, n))]
    jobs.run("experiments.explore_final", todo, workers=5, name="explore_pn50_tw", time_limit=21600,
             on_fail=lambda j, rc, s: jobs.failure(E.path(j[0], j[1], j[3], j[2]), rc, s, 21600, kind=j[0], dataset=j[1], net_id=j[2],
                                                  method=j[3]),
             log_of=lambda j: S.LOGS / "explore" / "final" / ("%s.log" % "_".join(j)))


def report():
    recs = {m: [jobs.read_ok(E.path(KIND, DS, m, n)) for n in nets()] for m in E.MAIN}
    rules = [r for r in E.ADDERS + E.PUBLISHED]
    rows = []
    for m, rs in recs.items():
        rs = [r for r in rs if r]
        row = [m, len(rs)]
        for k in rules:
            x = [r["rates"][k]["F_nodes"] for r in rs if k in r["rates"]]
            row.append("%s (%s)" % (E.f(statistics.mean(x), 3), E.f(max(x), 3)) if x else "-")
        rows.append(row)
    R = ["# E36: null một phần 50% trên ego_tw", "", "Sinh bằng `python3 -m experiments.explore_pn50_tw report`. Kế hoạch: `PLAN_E36.md`. "
         "Mỗi ô: trung bình (lớn nhất) tỉ lệ đỉnh null bị thêm.", ""]
    R += L._table(["Thuật toán", "đồ thị"] + rules, rows) + [""]
    (S.RESULTS / "explore" / "E36.md").write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
