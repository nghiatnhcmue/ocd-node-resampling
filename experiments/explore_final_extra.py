"""E34, phần mô tả: độ nhạy theo alpha, các thước đo khác, chia theo điều kiện, thời gian. Không chạy lại thuật toán."""

from __future__ import annotations

import statistics
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import settings as S
from bench import datasets, jobs
from experiments import explore_final as E, explore_layer as L, explore_post as P

ALPHAS = (0.01, 0.02, 0.03, 0.05)
SHOW = ("base", "D", "OSLOM_R", "R_D")
f = P.f


def rethreshold(rec, ch, alpha):
    use = {i for i, k in enumerate(rec["kept_folds"][ch]) if k > 0}
    n = sum(rec["fold_sizes"][i] for i in use)
    if not n:
        return None
    x = np.array([v for i, v in rec["tops"][ch]["C"] if i in use])
    floor = P.floors()["C"]
    for c in sorted({floor} | {v for v in x if v > floor}):
        if (x >= c).sum() / n <= alpha:
            return c
    return None


def adds_at(rec, ch, t):
    return [] if t is None else [(u, j) for u, j, v in rec["cells"][ch] if v >= t]


def _onmi(job):
    from bench import metrics
    ds, n, m = job
    S.preload_native_libs()
    rec = jobs.read_ok(E.path("net", ds, m, n))
    if not rec:
        return None
    g, truth = datasets.load(ds, n)
    key = "labeled_onmi_mgh" if ds in datasets.REAL else "onmi_mgh"
    out = {}
    for a in ALPHAS:
        for ch, name in (("raw", "D"), ("ref", "R_D")):
            cover = [set(c) for c in (rec["cover"] if ch == "raw" else rec["ref"])]
            adds = adds_at(rec, ch, rethreshold(rec, ch, a))
            for u, j in adds:
                cover[j].add(u)
            out[name, a] = (metrics.evaluate(ds, g, cover, truth).get(key, 0.0) if cover else 0.0, len(adds))
    return ds, n, m, out


def alpha_part(ds):
    js = [(ds, d["net_id"], m) for d in datasets.list_networks(ds) for m in E.MAIN]
    with ProcessPoolExecutor(1) as pool:
        got = [r for r in pool.map(_onmi, js, chunksize=20) if r]
    tab = E.load(ds)
    for _, n, m, out in got:
        for name in ("D", "R_D"):
            s, t = L._num(tab[m, name, n]["onmi"]), L._num(out[name, E.ALPHA][0])
            assert s == t or abs(s - t) < 1e-9, (n, m, name)
    R = []
    for name, ref in (("D", "base"), ("R_D", "OSLOM_R")):
        rows = []
        for m in E.MAIN:
            row = [m, f(E.mean_of(tab, ds, m, ref))]
            for a in ALPHAS:
                x = [(L._num(o[name, a][0]), o[name, a][1]) for _, _, mm, o in got if mm == m]
                row.append("%s (%.1f)" % (f(statistics.mean(v for v, _ in x if v is not None)), statistics.mean(k for _, k in x)))
            rows.append(row)
        R += ["### %s theo α: ONMI (mức thuộc thêm mỗi mạng)" % name, ""]
        R += L._table(["Thuật toán", ref] + ["α = %g" % a for a in ALPHAS], rows) + [""]
        for kind in E.KINDS:
            nets = E.extra_nets(ds, kind)
            if not nets:
                continue
            rows = []
            for m in E.MAIN:
                recs = [jobs.read_ok(E.path(kind, ds, m, n)) for n in nets]
                row = [m]
                for a in ALPHAS:
                    x = []
                    for r in recs:
                        ch = "raw" if name == "D" else "ref"
                        F = set(r["F"]) if "F" in r else None
                        hit = {u for u, _ in adds_at(r, ch, rethreshold(r, ch, a)) if F is None or u in F}
                        x.append(len(hit) / (len(F) if F is not None else r["n"]))
                    row.append("%s (%s)" % (f(statistics.mean(x), 3), f(max(x), 3)))
                rows.append(row)
            R += ["### %s theo α: đỉnh null bị thêm, %s" % (name, kind), ""]
            R += L._table(["Thuật toán"] + ["α = %g" % a for a in ALPHAS], rows) + [""]
    return R


def metric_part(ds):
    tab = E.load(ds)
    R = []
    for k, name in (("omega", "Omega"), ("f1", "F1 trung bình"), ("onf1", "ONF1"), ("coverage", "độ phủ"), ("memberships", "mức thuộc mỗi đỉnh")):
        R += ["### %s" % name, ""] + E.table_means(tab, ds, SHOW, k) + [""]
        if k in ("omega", "f1", "onf1"):
            R += E.table_tests({**E.tests(tab, ds, [("D", "base")], k), **E.tests(tab, ds, [("R_D", "OSLOM_R")], k)}) + [""]
    return R


def split_part(ds):
    tab = E.load(ds)
    info = {d["net_id"]: d for d in datasets.list_networks(ds)}
    R = []
    groups = {}
    for n in info:
        p = dict(x for x in (("mut", n.split("_mut")[1].split("_")[0]), ("muw", n.split("_muw")[1].split("_")[0]),
                             ("on", n.split("_on")[1].split("_")[0]), ("om", n.split("_om")[1].split("_")[0] if "_om" in n else "-")))
        groups.setdefault("(µt; µw) = (%s; %s)" % (p["mut"], p["muw"]), []).append(n)
        groups.setdefault("o_n = %s%s" % (p["on"], "" if p["on"] == "0" else ", o_m = %s" % p["om"]), []).append(n)
    for a, b in (("D", "base"), ("R_D", "OSLOM_R"), ("D", "OSLOM_R")):
        rows = []
        for g, nets in sorted(groups.items()):
            row = [g, len(nets)]
            for m in E.MAIN:
                d = [float(tab[m, a, n]["onmi"]) - float(tab[m, b, n]["onmi"]) for n in nets]
                row.append("%+.3f (%d/%d)" % (statistics.mean(d), sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)))
            rows.append(row)
        R += ["### %s − %s theo điều kiện: hiệu ONMI (số mạng hơn/kém)" % (a, b), ""]
        R += L._table(["nhóm", "mạng"] + list(E.MAIN), rows) + [""]
    by = {}
    for n in info:
        by.setdefault("(%s; %s)" % (n.split("_mut")[1].split("_")[0], n.split("_muw")[1].split("_")[0]), []).append(n)
    rows = []
    for g, nets in sorted(by.items()):
        row = [g]
        for m in E.MAIN:
            x = [tab[m, "D", n] for n in nets]
            k, w = sum(int(r["graded"]) for r in x), sum(int(r["false_adds"]) for r in x)
            row.append("%.1f / %s" % (statistics.mean(int(r["added"]) for r in x), f(w / k, 2) if k else "-"))
        rows.append(row)
    R += ["### D theo (µt; µw): mức thuộc thêm mỗi mạng / phần sai", ""] + L._table(["nhóm"] + list(E.MAIN), rows) + [""]
    for g in ("(0.2; 0.4)",):
        rows = [[m] + ["%+.4f (%d/%d)" % (statistics.mean(d), sum(v > 1e-12 for v in d), sum(v < -1e-12 for v in d))
                       for r in ("E", "C", "D", "Q05", "FRAC_D", "PRAW_D", "LFM")
                       for d in [[float(tab[m, r, n]["onmi"]) - float(tab[m, "base", n]["onmi"]) for n in by[g]]]] for m in E.MAIN]
        R += ["### Các cách thêm ở nhóm (µt; µw) = %s: hiệu ONMI so với phủ gốc (số mạng hơn/kém)" % g, ""]
        R += L._table(["Thuật toán", "E", "C", "D", "Q05", "FRAC_D", "PRAW_D", "LFM"], rows) + [""]
    return R


def main():
    L.BOOT_SEED = 2034
    R = ["# E34: phần mô tả", "",
         "Sinh bằng `python3 -m experiments.explore_final_extra`. Tính từ điểm đã lưu, không chạy lại thuật toán, không đổi kết luận của `E34.md`. "
         "α của quy tắc D là %g." % E.ALPHA, ""]
    for ds in E.PRIMARY:
        R += ["## %s" % datasets.LABEL[ds], ""] + alpha_part(ds) + (split_part(ds) if ds == "fresh3" else []) + metric_part(ds)
    (S.RESULTS / "explore" / "E34_EXTRA.md").write_text("\n".join(R), encoding="utf-8")
    print("Đã ghi E34_EXTRA.md")


if __name__ == "__main__":
    main()
