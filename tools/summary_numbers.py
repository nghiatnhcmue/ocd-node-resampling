"""Gom số liệu chính từ E34, E35 và E7 vào results/paper/summary.json.

    python3 -m tools.summary_numbers
"""

from __future__ import annotations

import json
import re
import statistics

import settings as S
from bench import datasets, jobs
from experiments import explore_final as E, explore_final_extra as X, explore_layer as L

RULES = ("base", "E", "Q05", "C", "D", "FRAC_D", "PRAW_D", "LFM", "CAS", "CAS_ADD", "OSLOM_R", "R_D")
CELLS = ("0.2_0.2", "0.4_0.4", "0.5_0.5", "0.4_0.2", "0.2_0.4")


def packed(res):
    return {"%s|%s|%s" % k: v and {x: v[x] for x in ("diff", "ci", "win", "lose", "tie", "p", "p_bh", "class", "n")} for k, v in res.items()}


# trong số đỉnh rút lại được OSLOM_R gán thêm: phần chưa thuộc cộng đồng nào trong phủ gốc
def refined_unassigned(ds, m):
    up = new = 0
    for n in E.extra_nets(ds, "pn0.2"):
        rec = jobs.read_ok(E.path("pn0.2", ds, m, n))
        if not rec:
            continue
        a, b = ([set(c) for c in rec[k]] for k in ("cover", "ref"))
        for u in rec["F"]:
            k = sum(u in c for c in a)
            if sum(u in c for c in b) > k:
                up += 1
                new += k == 0
    return [new, up]


def part(ds):
    tab = E.load(ds)
    T = lambda *p: packed(E.tests(tab, ds, list(p)))
    out = {"onmi": {r: {m: E.mean_of(tab, ds, m, r) for m in E.MAIN} for r in RULES}}
    out["tests"] = {"H1": T(("D", "base")), "H3": T(("D", "FRAC_D"), ("D", "LFM")),
                    "H4": T(("D", "OSLOM_R"), ("D", "CAS"), ("D", "CAS_ADD")), "H5": T(("R_D", "OSLOM_R")), "Q05": T(("D", "Q05")),
                    "C": T(("D", "C")), "PRAW_D": T(("D", "PRAW_D"))}
    out["metrics"] = {k: {r: {m: E.mean_of(tab, ds, m, r, k) for m in E.MAIN} for r in ("base", "D", "OSLOM_R", "R_D")}
                      for k in ("omega", "f1", "onf1", "coverage")}
    out["metric_tests"] = {k: packed({**E.tests(tab, ds, [("D", "base")], k), **E.tests(tab, ds, [("R_D", "OSLOM_R")], k)})
                           for k in ("omega", "f1", "onf1")}
    out["adds"] = {}
    for r in ("E", "Q05", "C", "D", "FRAC_D", "R_D"):
        out["adds"][r] = {}
        for m in E.MAIN:
            x = [v for (mm, rr, _), v in tab.items() if mm == m and rr == r]
            g, w = sum(int(v["graded"]) for v in x), sum(int(v["false_adds"]) for v in x)
            out["adds"][r][m] = {"mean": statistics.mean(int(v["added"]) for v in x), "false": w / g if g else None,
                                 "inf": sum(v["threshold"] == "" for v in x)}
    out["rates"] = {}
    for kind in E.KINDS:
        if E.extra_nets(ds, kind):
            out["rates"][kind] = {r: {m: [statistics.mean(v), max(v), len(v)] for m in E.MAIN if (v := E.rates(ds, kind, m, r))}
                                  for r in RULES if r != "base"}
    if E.extra_nets(ds, "pn0.2"):
        out["refine_unassigned"] = {m: refined_unassigned(ds, m) for m in E.MAIN}
    out["missing"] = {m: sum((m, "base", d["net_id"]) not in tab for d in datasets.list_networks(ds)) for m in E.MAIN}
    return out


# bảng theo alpha đã có trong E34_EXTRA.md; đọc lại từ đó để không tính hai lần
def alpha_tables():
    text = (S.RESULTS / "explore" / "E34_EXTRA.md").read_text(encoding="utf-8")
    out = {}
    for ds in E.PRIMARY:
        sec = text.split("## %s\n" % datasets.LABEL[ds])[1]
        sec = re.split(r"\n## ", sec)[0]
        res = {"onmi": {}, "rate": {}}
        for title, body in re.findall(r"### D theo α: (.+?)\n\n((?:\|.*\n)+)", sec):
            rows = [[c.strip() for c in l.strip("|\n").split("|")] for l in body.splitlines()]
            for r in rows[2:]:
                for a, c in zip(X.ALPHAS, r[-len(X.ALPHAS):]):
                    v = float(c.split()[0])
                    if title.startswith("ONMI"):
                        res["onmi"].setdefault(str(a), []).append(v)
                    else:
                        res["rate"].setdefault(str(a), []).append(v)
        out[ds] = {str(a): {"onmi": statistics.mean(res["onmi"][str(a)]), "worst": max(res["rate"][str(a)])} for a in X.ALPHAS}
    return out


def conditions():
    tab = E.load("fresh3")
    ids = [d["net_id"] for d in datasets.list_networks("fresh3")]
    grp = {}
    for n in ids:
        grp.setdefault("%s_%s" % (n.split("_mut")[1].split("_")[0], n.split("_muw")[1].split("_")[0]), []).append(n)
        grp.setdefault("overlap" if "_on0_" not in n else "no_overlap", []).append(n)
    out = {}
    for g, nets in grp.items():
        out[g] = {"nets": len(nets)}
        for m in E.MAIN:
            d = [float(tab[m, "D", n]["onmi"]) - float(tab[m, "base", n]["onmi"]) for n in nets]
            x = [tab[m, "D", n] for n in nets]
            k, w = sum(int(r["graded"]) for r in x), sum(int(r["false_adds"]) for r in x)
            out[g][m] = {"diff": statistics.mean(d), "win": sum(v > 1e-12 for v in d), "lose": sum(v < -1e-12 for v in d), "false": w / k if k else None}
    assert set(CELLS) < set(out)
    out["drop_02_04"] = {r: {m: statistics.mean(float(tab[m, r, n]["onmi"]) - float(tab[m, "base", n]["onmi"]) for n in grp["0.2_0.4"]) for m in E.MAIN}
                         for r in ("E", "C", "Q05", "FRAC_D", "LFM", "D")}
    return out


def sizes():
    out = {}
    for ds in E.PRIMARY + ("nocd_fb",):
        n, e, k, cov = [], [], [], []
        for d in datasets.list_networks(ds):
            g, t = datasets.load(ds, d["net_id"])
            n.append(g.number_of_nodes())
            e.append(g.number_of_edges())
            k.append(len(t))
            cov.append(len(set().union(*map(set, t))) / len(g))
        out[ds] = {"nets": len(n), "n": [min(n), max(n)], "m": [min(e), max(e)], "k": [min(k), statistics.median(k), max(k)], "cov": statistics.median(cov)}
    return out


# E7: p-value của đỉnh trong và ngoài cộng đồng trên null CCM
def asymmetry():
    r = [x.split("&") for x in (S.RESULTS / "paper" / "tables" / "addonly.tex").read_text(encoding="utf-8").splitlines() if "&" in x and "Detector" not in x]
    num = lambda x: None if "--" in x and "[" not in x else float(x)
    return {x[0].strip(): {"comm": int(x[1]), "in_fixed": num(x[2]), "in_data": num(x[3]), "out_fixed": num(x[4]), "out_data": num(x[5]),
                           "ratio": x[6].replace("\\\\", "").strip()} for x in r}


def _adds_summary(tab, r):
    out = {}
    for m in E.MAIN:
        x = [v for (mm, rr, _), v in tab.items() if mm == m and rr == r]
        g, w = sum(int(v["graded"]) for v in x), sum(int(v["false_adds"]) for v in x)
        out[m] = {"mean": statistics.mean(int(v["added"]) for v in x), "false": w / g if g else None,
                  "inf": sum(v["threshold"] == "" for v in x)}
    return out


def extra_lfr():
    out = {}
    rules = ("base", "E", "Q05", "C", "D", "OSLOM_R", "R_D")
    for ds in ("test1", "test2", "fresh2"):
        if not E.scores_path(ds).exists():
            continue
        tab = E.load(ds)
        out[ds] = {
            "nets": len(datasets.list_networks(ds)),
            "units": len(set(E.unit(ds).values())),
            "onmi": {r: {m: E.mean_of(tab, ds, m, r) for m in E.MAIN} for r in rules},
            "h1": packed(E.tests(tab, ds, [("D", "base")])),
            "h5": packed(E.tests(tab, ds, [("R_D", "OSLOM_R")])),
            "adds_D": _adds_summary(tab, "D"),
        }
    return out or None


def n5000_summary():
    ds = datasets.LARGE
    if not E.scores_path(ds).exists():
        return None
    tab = E.load(ds)
    nets = [d["net_id"] for d in datasets.list_networks(ds)]
    rules = ("base", "E", "Q05", "C", "D", "OSLOM_R", "R_D")

    def pair_diff(a, b):
        res = {}
        for m in E.MAIN:
            ds_ = [float(tab[m, a, n]["onmi"]) - float(tab[m, b, n]["onmi"]) for n in nets if (m, a, n) in tab and (m, b, n) in tab]
            res[m] = {"diff": statistics.mean(ds_), "win": sum(v > 1e-12 for v in ds_), "lose": sum(v < -1e-12 for v in ds_)}
        return res

    return {
        "nets": len(nets),
        "onmi": {r: {m: E.mean_of(tab, ds, m, r) for m in E.MAIN} for r in rules},
        "diff_D_base": pair_diff("D", "base"),
        "diff_RD_R": pair_diff("R_D", "OSLOM_R"),
        "adds_D": _adds_summary(tab, "D"),
    }


def rep_b_summary():
    p = S.RESULTS / "explore" / "E35.md"
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8")
    tables = {}
    for title, body in re.findall(r"## (.+?)\n\n((?:\|.*\n)+)", text):
        rows = [[c.strip() for c in l.strip("|\n").split("|")] for l in body.splitlines()]
        heads = rows[0][1:]
        tables[title] = {r[0]: dict(zip(heads, r[1:])) for r in rows[2:]}
    return {"tables": tables}


def timing_summary():
    p = S.RESULTS / "explore" / "final" / "timing_idle.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    out = {"main": list(E.MAIN), "alpha": E.ALPHA, "folds": E.FOLDS, "null_max": L.NULL_MAX, "t_fixed": E.CAL.T_MIN, "q05": E.Q05,
           "frac_floor": E.P.floors()["FRAC_C"], "sets": {ds: part(ds) for ds in E.PRIMARY + ("nocd_fb",)}, "alpha_tab": alpha_tables(),
           "cond": conditions(), "sizes": sizes(), "asym": asymmetry(),
           "tau": {k: jobs.read_ok(E.RF.TAU_FILE)[k] for k in ("CAS", "CAS_ADD")},
           "extra_lfr": extra_lfr(), "n5000": n5000_summary(), "rep_b": rep_b_summary(), "timing": timing_summary()}
    p = S.RESULTS / "paper" / "summary.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Đã ghi", p)


if __name__ == "__main__":
    main()
