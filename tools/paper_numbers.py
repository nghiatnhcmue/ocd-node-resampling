# Sinh số, bảng và hình cho lớp xác nhận từ kết quả E7, E20-E27; ghi results/paper/.
#   python3 tools/paper_numbers.py
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import settings as S  # noqa: E402
from bench import datasets, jobs  # noqa: E402
from experiments import explore_audit as e7  # noqa: E402
from experiments import explore_calib as C  # noqa: E402
from experiments import explore_layer as L  # noqa: E402
from experiments import explore_layer_fresh as F  # noqa: E402
from experiments import explore_post as P  # noqa: E402
from experiments import explore_xfit as X  # noqa: E402

OUT = S.RESULTS / "paper"
TAB = OUT / "tables"
FIG = OUT / "figures"
MAIN = L.MAIN
NAME = {"oslom": "OSLOM", "clusterone": "ClusterONE", "infomap": "Infomap", "slpa": "SLPA", "bigclam": "BigCLAM",
        "danmf": "DANMF", "aslpaw": "ASLPAw", "wghac": "wGHAC", "dotccm": "DOT-CCM"}
TEX = {"oslom": "Oslom", "clusterone": "Clusterone", "infomap": "Infomap", "slpa": "Slpa", "bigclam": "Bigclam",
       "danmf": "Danmf"}
MACROS = {}


def mac(name, value):
    MACROS[name] = value.replace("$-$", "-")


def f(x, nd=3):
    return "--" if x is None or x != x else "%.*f" % (nd, x)


def sgn(x, nd=3):
    if x is None or x != x:
        return "--"
    while nd < 5 and x != 0 and round(x, nd) == 0:
        nd += 1
    return ("%+.*f" % (nd, x)).replace("-", "$-$")


def table(path, head, rows, cols=None, note=None):
    cols = cols or "l" + "r" * (len(head) - 1)
    L_ = ["\\begin{tabular}{%s}" % cols, "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for r in rows:
        L_.append("\\midrule" if r == "MID" else " & ".join(str(x) for x in r) + " \\\\")
    L_ += ["\\bottomrule", "\\end{tabular}"]
    (TAB / path).write_text("\n".join(L_) + "\n", encoding="utf-8")


def load_csv(p):
    with open(p, encoding="utf-8") as fh:
        return {(r["dataset"], r["method"], r["rule"], r["net_id"]): r for r in csv.DictReader(fh) if r["status"] == "ok"}


def classify(tab, ds, methods, rule, seed):
    L.BOOT_SEED = seed
    res = {m: L.compare(tab, ds, m, rule) for m in methods}
    ok = [m for m in methods if res[m]]
    for m, p in zip(ok, L.bh([res[m]["p"] for m in ok])):
        res[m]["p_bh"] = p
    return res


# --- E7: sai lệch chọn lọc ---
def addonly():
    rng = np.random.default_rng(7400)
    rows, ins, fixed, down, elig, ratio = [], [], [], 0, 0, {}
    for m in e7.METHODS + ("dotccm",):
        rs = [r for p in sorted((e7.OUT / "null" / m).glob("*/*/rep*.json")) if (r := jobs.read_ok(p))]
        if not rs:
            continue

        def per_net(fn):
            d = defaultdict(list)
            for r in rs:
                v = fn(r)
                if v is not None:
                    d[(r["dataset"], r["net_id"])].append(v)
            return {k: float(np.mean(v)) for k, v in d.items()}
        v = {(s, w): per_net(lambda r, s=s, w=w: r[s][w]["rate"] if w in r[s] else None)
             for s in ("data", "fixed") for w in ("inside", "outside")}

        def rat(w):
            keys = [k for k in v[("data", w)] if k in v[("fixed", w)]]
            a, b = (np.array([v[(s, w)][k] for k in keys]) for s in ("data", "fixed"))
            if not len(a):
                return (float("nan"),) * 3
            i = rng.integers(0, len(a), (10000, len(a)))
            with np.errstate(all="ignore"):
                q = a[i].mean(1) / b[i].mean(1)
            return a.mean() / b.mean(), float(np.quantile(q, 0.025)), float(np.quantile(q, 0.975))
        mean = lambda s, w: float(np.mean(list(v[(s, w)].values()))) if v[(s, w)] else float("nan")
        n_com = sum(r["data"]["kept"] for r in rs)
        rat("inside")
        ho = rat("outside")
        if m != "dotccm":
            fixed += [mean("fixed", "inside"), mean("fixed", "outside")]
            if n_com >= 30:
                elig += 1
                ins.append(mean("data", "inside"))
                down += ho[0] < 0.9 and ho[2] < 1
            ratio[m] = ho[0]
        rows.append([NAME[m] + (" (ref.)" if m == "dotccm" else ""), n_com, f(mean("fixed", "inside")),
                     f(mean("data", "inside")), f(mean("fixed", "outside")), f(mean("data", "outside")),
                     "%s [%s, %s]" % (f(ho[0], 2), f(ho[1], 2), f(ho[2], 2))])
    table("addonly.tex", ["Detector", "Comm.", "In, fixed", "In, data", "Out, fixed", "Out, data", "Out ratio [95\\% CI]"],
          rows)
    mac("fixedlo", f(min(fixed))), mac("fixedhi", f(max(fixed)))
    mac("insidelo", f(min(ins))), mac("insidehi", f(max(ins)))
    mac("outsidedown", str(down)), mac("outsideelig", str(elig)), mac("danmfratio", f(ratio["danmf"], 2))


# --- E20, E21, E22: quy tắc E ---
SETS = (("BMone", "test1", "layer"), ("BMtwo", "test2", "layer"), ("Fone", "fresh1", "layer_fresh"),
        ("Ftwo", "fresh2", "calib"))


def fixed_rule(tabs):
    e20 = tabs["layer"]
    both = {}
    L.BOOT_SEED = 2020
    for ds in ("test1", "test2"):
        for m in MAIN:
            both[(m, ds)] = L.compare(e20, ds, m, "E")
    keys = [k for k in both if both[k]]
    for k, p in zip(keys, L.bh([both[k]["p"] for k in keys])):
        both[k]["p_bh"] = p
    res = {ds: {m: both[(m, ds)] for m in MAIN} for ds in ("test1", "test2")}
    res["fresh1"] = classify(tabs["layer_fresh"], "fresh1", MAIN, "E", 2021)
    res["fresh2"] = classify(tabs["calib"], "fresh2", MAIN, "E", 2022)
    rows, gains = [], []
    for m in MAIN + ("aslpaw", "wghac", "dotccm"):
        row = [NAME[m]]
        for tag, ds, key in SETS:
            if m in MAIN:
                v = res[ds][m]
            elif key == "calib" or (m in ("aslpaw", "wghac") and ds not in ("test1", "test2")):
                v = None
            else:
                v = L.compare(tabs[key], ds, m, "E")
            if v:
                cell = "%s (%d/%d)" % (sgn(v["diff"]), v["win"], v["lose"])
                if m in MAIN and v["p_bh"] <= L.Q and v["diff"] > 0:
                    cell = "\\textbf{%s}" % cell
                row.append(cell)
                if m in MAIN:
                    mac("dE%s%s" % (tag, TEX[m]), sgn(v["diff"]))
                    gains.append(v["diff"])
            else:
                row.append("--")
        rows.append(row)
        if m == "danmf":
            rows.append("MID")
    table("fixed_rule.tex", ["Detector", "BM1", "BM2", "Fresh1", "Fresh2"], rows)
    mac("dEmin", sgn(min(gains))), mac("dEmax", sgn(max(gains)))
    return res


def null_rates():
    sets = {"held": ("layer", ["%s" % d for d in datasets.LOCKED]), "N5": ("layer", [datasets.LARGE]),
            "Fone": ("layer_fresh", ["fresh1"]), "Ffive": ("layer_fresh", ["fresh5"]), "Ftwo": ("calib", ["fresh2"])}
    out = {}
    for tag, (exp, dss) in sets.items():
        for m in MAIN:
            rs = [jobs.read_ok(p) for ds in dss for p in sorted((S.RESULTS / "explore" / exp / "null" / ds / m).glob("*.json"))]
            rs = [r for r in rs if r]
            out[(tag, m)] = rs
    rows = []
    for m in MAIN:
        row = [NAME[m]]
        for tag in ("held", "N5", "Fone", "Ffive", "Ftwo"):
            rs = out[(tag, m)]
            row.append(f(statistics.mean(r["rules"]["E"]["nodes"] for r in rs)) if rs else "--")
        rs = out[("Ftwo", m)]
        cval = statistics.mean(r["rules"]["C"]["nodes"] for r in rs)
        row.append(f(cval))
        row.append("%d/%d" % (sum(r["kept"] >= 2 for r in out[("Ftwo", m)]), len(out[("Ftwo", m)])))
        thr = [r["threshold"] for r in rs if r["threshold"] is not None]
        row.append(f(statistics.median(thr), 2) if thr else "$\\infty$")
        rows.append(row)
        mac("nullEheld%s" % TEX[m], f(statistics.mean(r["rules"]["E"]["nodes"] for r in out[("held", m)])))
        mac("nullEFone%s" % TEX[m], f(statistics.mean(r["rules"]["E"]["nodes"] for r in out[("Fone", m)])))
        mac("nullEFtwo%s" % TEX[m], f(statistics.mean(r["rules"]["E"]["nodes"] for r in out[("Ftwo", m)])))
        mac("nullCFtwo%s" % TEX[m], f(cval))
        mac("nullCmaxFtwo%s" % TEX[m], f(max(r["rules"]["C"]["nodes"] for r in rs)))
    table("nulls.tex", ["Detector", "Held-out", "N5000", "Fresh1", "Fresh5", "Fresh2", "Fresh2, $\\mathsf{C}$",
                        "$\\ge2$ comm.", "$t^\\ast$"], rows)
    return out


def calibrated(tabs, nulls):
    tab = tabs["calib"]
    e = classify(tab, "fresh2", MAIN, "E", 2022)
    c = classify(tab, "fresh2", MAIN, "C", 2022)
    rows = []
    for m in MAIN:
        v, w = e[m], c[m]
        thr = [L._num(tab[k]["threshold"]) for k in tab if k[0] == "fresh2" and k[1] == m and k[2] == "C"]
        thr = [x for x in thr if x is not None]
        rows.append([NAME[m], f(w["b"]), f(v["a"]), f(w["a"]), "%s [%s, %s]" % (sgn(w["diff"]), sgn(w["ci"][0]), sgn(w["ci"][1])),
                     "%d/%d" % (w["win"], w["lose"]), "%.1e" % w["p_bh"], "%s [%s, %s]" % (f(statistics.median(thr), 2),
                     f(min(thr), 2), f(max(thr), 2)), "%.0f / %.0f" % (v["added"], w["added"]),
                     "%s / %s" % (f(v["fdp"]), f(w["fdp"]))])
        mac("dCFtwo%s" % TEX[m], sgn(w["diff"]))
        mac("tstar%s" % TEX[m], f(statistics.median(thr), 2))
        mac("fdpEFtwo%s" % TEX[m], f(v["fdp"]))
        mac("fdpCFtwo%s" % TEX[m], f(w["fdp"]))
    table("calibrated.tex", ["Detector", "Base", "$\\mathsf{E}$", "$\\mathsf{C}$", "$\\mathsf{C}-$base [95\\% CI]", "W/L",
                             "$p_{\\mathrm{BH}}$", "$t^\\ast$ median [range]", "Added E/C", "FDP E/C"], rows)
    mac("nCimproved", str(sum(1 for m in MAIN if c[m]["p_bh"] <= L.Q and c[m]["diff"] > 0)))
    # theo chồng lấn
    nets = {d["net_id"]: d for d in datasets.list_networks("fresh2")}
    for rule in ("E", "C"):
        for part, keep in (("Non", lambda d: int(d["on"]) == 0), ("Ov", lambda d: int(d["on"]) > 0)):
            ds = [statistics.mean(float(tab[("fresh2", m, rule, n)]["onmi_mgh"]) - float(tab[("fresh2", m, "base", n)]["onmi_mgh"])
                                  for n, d in nets.items() if keep(d)) for m in MAIN]
            mac("ovl%s%sMin" % (rule, part), sgn(min(ds))), mac("ovl%s%sMax" % (rule, part), sgn(max(ds)))
    worst = min(float(tab[("fresh2", m, "C", n)]["onmi_mgh"]) - float(tab[("fresh2", m, "base", n)]["onmi_mgh"])
                for n, d in nets.items() if int(d["on"]) == 0 for m in MAIN)
    mac("ovlCNonNetWorst", sgn(worst))
    return e, c


def ablation(tabs):
    tab = tabs["layer_fresh"]
    L.BOOT_SEED = 2021
    rows = []
    for m in MAIN:
        row = [NAME[m]]
        for r in L.RULES:
            v = L.compare(tab, "fresh1", m, r)
            row.append("%s / %s" % (sgn(v["diff"]), f(v["fdp"], 2)))
        rows.append(row)
    rows.append("MID")
    row = ["Null rate"]
    for r in L.RULES:
        vals = []
        for m in MAIN:
            rs = [jobs.read_ok(p) for p in sorted((S.RESULTS / "explore" / "layer_fresh" / "null" / "fresh1" / m).glob("*.json"))]
            vals.append(statistics.mean(x["rules"][r]["nodes"] for x in rs if x))
        row.append(f(max(vals)) if vals else "--")
    rows.append(row)
    table("ablation.tex", ["Detector", "$\\mathsf{E}$", "no share", "no BH", "$t=0.25$", "$t=1$", "$t=2$"], rows)


def protein(tabs):
    e20, cb = tabs["layer"], tabs.get("calib_bench", {})
    rows = []
    for m in MAIN:
        row = [NAME[m]]
        for k in ("cx_mmr", "cx_acc", "cx_frac", "cx_onmi_mgh"):
            vals = []
            for rule, t in (("base", e20), ("E", e20), ("C", cb)):
                xs = [L._num(t[x][k]) for x in t if x[0] == "test3" and x[1] == m and x[2] == rule]
                xs = [x for x in xs if x is not None]
                vals.append(f(statistics.mean(xs)) if xs else "--")
            row.append(" / ".join(vals))
        rows.append(row)
    table("protein.tex", ["Detector", "MMR", "Acc", "Frac", "ONMI (CYC2008)"], rows)
    best = (0.0, "")
    for m in MAIN:
        for k, lab in (("cx_mmr", "MMR"), ("cx_acc", "Acc"), ("cx_frac", "Frac"), ("cx_onmi_mgh", "ONMI")):
            vals = {}
            for rule in ("base", "E"):
                xs = [L._num(e20[x][k]) for x in e20 if x[0] == "test3" and x[1] == m and x[2] == rule]
                vals[rule] = statistics.mean(x for x in xs if x is not None)
            d = vals["E"] - vals["base"]
            if abs(d) > abs(best[0]):
                best = (d, "%s, %s" % (NAME[m], lab))
    mac("protmaxE", sgn(best[0])), mac("protmaxEwhere", best[1])
    best = (0.0, "")
    for m in MAIN:
        for k, lab in (("cx_mmr", "MMR"), ("cx_acc", "Acc"), ("cx_frac", "Frac"), ("cx_onmi_mgh", "ONMI")):
            xb = [L._num(e20[x][k]) for x in e20 if x[0] == "test3" and x[1] == m and x[2] == "base"]
            xc = [L._num(cb[x][k]) for x in cb if x[0] == "test3" and x[1] == m and x[2] == "C"]
            xb, xc = [x for x in xb if x is not None], [x for x in xc if x is not None]
            if xb and xc:
                d = statistics.mean(xc) - statistics.mean(xb)
                if abs(d) > abs(best[0]):
                    best = (d, "%s, %s" % (NAME[m], lab))
    mac("protmaxC", sgn(best[0]) if best[1] else "??"), mac("protmaxCwhere", best[1] or "??")


def bench_c(tabs):
    cb = tabs.get("calib_bench")
    rows = []
    if not cb:
        table("bench_c.tex", ["Detector", "BM1", "BM2", "N5000"], [["(pending)", "", "", ""]])
        for tag in ("BMone", "BMtwo", "Nfive"):
            for m in MAIN:
                mac("dC%s%s" % (tag, TEX[m]), "??")
        return
    tab = dict(tabs["layer"])
    tab.update(cb)
    L.BOOT_SEED = 2020
    for m in MAIN:
        row, ths = [NAME[m]], []
        for tag, ds in (("BMone", "test1"), ("BMtwo", "test2"), ("Nfive", datasets.LARGE)):
            v = L.compare(tab, ds, m, "C")
            th = [L._num(r["threshold"]) for k, r in cb.items() if k[0] == ds and k[1] == m and k[2] == "C"]
            th = [t for t in th if t is not None]
            ths.append(f(statistics.median(th), 2) if th else "--")
            mac("tC%s%s" % (tag, TEX[m]), ths[-1])
            if v:
                row.append("%s $\\to$ %s (%s)" % (f(v["b"]), f(v["a"]), sgn(v["diff"])))
                mac("dC%s%s" % (tag, TEX[m]), sgn(v["diff"]))
                mac("wlC%s%s" % (tag, TEX[m]), "%d/%d" % (v["win"], v["lose"]))
                mac("addC%s%s" % (tag, TEX[m]), f(v["added"], 1))
            else:
                row.append("--")
        rows.append(row + [" / ".join(ths)])
    worst = None
    for (ds, m, rule, n), r in cb.items():
        if ds == datasets.LARGE and rule == "C" and m in MAIN and (ds, m, "base", n) in tab:
            d = L._num(r["onmi_mgh"]) - L._num(tab[(ds, m, "base", n)]["onmi_mgh"])
            worst = d if worst is None else min(worst, d)
    mac("nfiveWorst", sgn(worst, 4) if worst is not None else "??")
    table("bench_c.tex", ["Detector", "BM1", "BM2", "N5000", "$t^*$ (median)"], rows)


def more(tabs):
    rows = []
    specs = (("BM1", "layer", "test1", "E", 2020), ("BM2", "layer", "test2", "E", 2020),
             ("Fresh1", "layer_fresh", "fresh1", "E", 2021), ("Fresh2", "calib", "fresh2", "C", 2022))
    for m in MAIN:
        row = [NAME[m]]
        for _, key, ds, rule, seed in specs:
            L.BOOT_SEED = seed
            cells = []
            for k in ("omega", "f1"):
                v = L.compare(tabs[key], ds, m, rule, k)
                cells.append(sgn(v["diff"]))
            row.append(" / ".join(cells))
        rows.append(row)
    table("more.tex", ["Detector"] + ["%s (%s)" % (lab, "$\\mathsf{%s}$" % rule) for lab, _, _, rule, _ in specs], rows)


def cost(tabs):
    tab = tabs["calib"]
    rows = []
    for m in MAIN:
        det = [jobs.read_ok(p)["seconds"] for p in sorted((C.SRC / "fresh2" / m).glob("*.json"))]
        se = [L._num(tab[k]["layer_seconds"]) for k in tab if k[:3] == ("fresh2", m, "E")]
        sc = [L._num(tab[k]["layer_seconds"]) for k in tab if k[:3] == ("fresh2", m, "C")]
        five = [L._num(tabs["layer"][k]["layer_seconds"]) for k in tabs["layer"] if k[:3] == (datasets.LARGE, m, "E")]
        rows.append([NAME[m], f(statistics.median(det), 1), f(statistics.median(se), 1), f(statistics.median(sc), 1),
                     f(statistics.median(five), 0)])
    table("cost.tex", ["Detector", "Detector run", "$\\mathsf{E}$", "$\\mathsf{C}$ (incl.\\ calibration)", "$\\mathsf{E}$, N5000"],
          rows)


def gain(v, nd=3):
    return "%s [%s, %s]" % (sgn(v["diff"], nd), sgn(v["ci"][0], nd), sgn(v["ci"][1], nd))


# đậm: hơn sau BH; nghiêng: kém sau BH
def mark(v, cell):
    return {"hơn": "\\textbf{%s}", "kém": "\\textit{%s}"}.get(v["class"], "%s") % cell


# --- E24: so với cách hậu xử lý đơn giản; E26: mọi sàn ---
def baselines(post):
    L.BOOT_SEED = P.BOOT_SEED
    res = P.classify({(m, b): P.pair(post, "fresh2", m, "C", b) for b in ("FRAC_C", "LFM") for m in MAIN})
    mean = lambda m, r: P.mean_of(post, "fresh2", m, r, "onmi_mgh")
    rows = []
    for m in MAIN:
        a, b = res[(m, "FRAC_C")], res[(m, "LFM")]
        rows.append([NAME[m], f(mean(m, "base")), f(mean(m, "C")), f(mean(m, "FRAC_C")), f(mean(m, "LFM")),
                     mark(a, gain(a)), mark(b, gain(b))])
    table("baselines.tex", ["Detector", "Base", "$\\mathsf{C}$", "\\textsc{Frac}", "\\textsc{Fit}",
                            "$\\mathsf{C}-$\\textsc{Frac} [95\\% CI]", "$\\mathsf{C}-$\\textsc{Fit} [95\\% CI]"], rows)
    three = ("C", "FRAC_C", "LFM")
    table("baselines_side.tex", ["Detector", "Added per network", "FDP of additions", "Null rate"],
          [[NAME[m], " / ".join(f(P.fdp(post, "fresh2", m, r)[1], 0) for r in three),
            " / ".join(f(P.fdp(post, "fresh2", m, r)[0], 2) for r in three),
            " / ".join(f(P.null_rates("fresh2", m, r)[0]) for r in three)] for m in MAIN])
    for b, t in (("FRAC_C", "Frac"), ("LFM", "Fit")):
        up = [res[(m, b)]["diff"] for m in MAIN if res[(m, b)]["class"] == "hơn"]
        mac("n%sup" % t, str(len(up))), mac("d%slo" % t, sgn(min(up))), mac("d%shi" % t, sgn(max(up)))
        mac("n%sdown" % t, str(sum(res[(m, b)]["class"] == "kém" for m in MAIN)))
        mac("d%sDanmf" % t, sgn(res[("danmf", b)]["diff"]))
        mac("null%smax" % t, f(max(P.null_rates("fresh2", m, b)[0] for m in MAIN)))
        fd = [P.fdp(post, "fresh2", m, b)[0] for m in MAIN]
        mac("fdp%slo" % t, f(min(fd), 2)), mac("fdp%shi" % t, f(max(fd), 2))
        mac("n%sharm" % t, str(sum(mean(m, b) < mean(m, "base") for m in MAIN)))
    fd = [P.fdp(post, "fresh2", m, "C")[0] for m in MAIN]
    mac("fdpClo", f(min(fd), 2)), mac("fdpChi", f(max(fd), 2))
    mac("addCDanmf", f(P.fdp(post, "fresh2", "danmf", "C")[1], 0)), mac("addFracDanmf", f(P.fdp(post, "fresh2", "danmf", "FRAC_C")[1], 0))
    mac("fdpFracDanmf", f(P.fdp(post, "fresh2", "danmf", "FRAC_C")[0]))
    mac("fracfloor", "%.2f" % P.floors()["FRAC_C"])
    mac("prawOslom", f(mean("oslom", "PRAW_C"), 2)), mac("prawInfomap", f(mean("infomap", "PRAW_C"), 2))
    mac("prawSlpa", f(mean("slpa", "PRAW_C"), 2))

    with (S.RESULTS / "explore" / "floor" / "scores.csv").open(encoding="utf-8") as fh:
        fl = {(r["dataset"], r["method"], r["floor"], r["net_id"]): float(r["onmi"]) for r in csv.DictReader(fh)
              if r["onmi"] not in ("", "None")}
    grid = sorted({k[2] for k in fl})
    nets = [d["net_id"] for d in datasets.list_networks("fresh2")]
    fm = {(m, g): statistics.mean(fl[("fresh2", m, g, n)] for n in nets) for m in MAIN for g in grid}
    rows, best = [], {}
    for m in MAIN:
        g = max(grid, key=lambda x: fm[(m, x)])
        best[m] = mean(m, "C") - fm[(m, g)]
        rows.append([NAME[m], f(mean(m, "C"))] + [("\\textbf{%s}" if x == g else "%s") % f(fm[(m, x)]) for x in grid] + [sgn(best[m])])
    table("floors.tex", ["Detector", "$\\mathsf{C}$"] + grid + ["$\\mathsf{C}-$best"], rows)
    others = [best[m] for m in MAIN if m != "danmf"]
    mac("bestlo", sgn(min(others))), mac("besthi", sgn(max(others))), mac("bestDanmf", sgn(best["danmf"]))


# --- E25: mạng thật có nhãn ---
def real(post):
    L.BOOT_SEED = P.BOOT_SEED
    ds, k = "nocd_fb", P.metric_of("nocd_fb")
    res = P.classify({m: P.pair(post, ds, m, "C", "base") for m in MAIN})
    sim = P.classify({(m, b): P.pair(post, ds, m, "C", b) for b in ("FRAC_C", "LFM") for m in MAIN})
    rows = []
    for m in MAIN:
        v = res[m]
        rows.append([NAME[m], f(v["b"]), f(v["a"]), mark(v, gain(v)), "%d/%d" % (v["win"], v["lose"]), f(v["p_bh"], 3),
                     f(P.mean_of(post, ds, m, "FRAC_C", k)), f(P.mean_of(post, ds, m, "LFM", k)),
                     f(P.fdp(post, ds, m, "C")[0], 2), f(P.null_rates(ds, m, "C")[0])])
    table("facebook.tex", ["Detector", "Base", "$\\mathsf{C}$", "$\\mathsf{C}-$base [95\\% CI]", "W/L", "$p_{\\mathrm{BH}}$",
                           "\\textsc{Frac}", "\\textsc{Fit}", "FDP $\\mathsf{C}$", "Null $\\mathsf{C}$"], rows)
    mac("fbup", str(sum(v["class"] == "hơn" for v in res.values()))), mac("fbdown", str(sum(v["class"] == "kém" for v in res.values())))
    mac("fbBigclam", sgn(res["bigclam"]["diff"])), mac("fbDanmf", sgn(res["danmf"]["diff"]))
    rest = [res[m]["diff"] for m in MAIN if res[m]["class"] == "không khác"]
    mac("fbrestlo", sgn(min(rest))), mac("fbresthi", sgn(max(rest)))
    mac("fbsimdiff", str(sum(v["class"] != "không khác" for v in sim.values())))
    mac("fbnullmax", f(max(P.null_rates(ds, m, "C")[0] for m in MAIN)))
    fd = [P.fdp(post, ds, m, "C")[0] for m in MAIN]
    mac("fbfdplo", f(min(fd), 2)), mac("fbfdphi", f(max(fd), 2))
    km = P.metric_of("nocd_mag")
    val = lambda m, r, n: float(post[("nocd_mag", m, r, n)][km])
    low = [m for m in MAIN if all(val(m, r, n) < 0.01 for n in ("mag_eng", "mag_cs") for r in ("base", "C"))]
    mac("maglow", str(len(low)))
    for n, t in (("mag_eng", "Eng"), ("mag_cs", "Cs")):
        mac("mag%sbase" % t, f(val("infomap", "base", n))), mac("mag%sC" % t, f(val("infomap", "C", n)))


# --- E27: cross-fitting theo phần đỉnh ---
def crossfit(post):
    L.BOOT_SEED = 2027
    tab = load_csv(X.OUT / "scores.csv")
    tab.update({k: r for k, r in post.items() if k[0] == "fresh2" and k[2] in ("base", "C")})
    a = P.classify({m: P.pair(tab, "fresh2", m, "XFQ", "base") for m in MAIN})
    b = P.classify({m: P.pair(tab, "fresh2", m, "XFQ", "C") for m in MAIN})
    nul = {m: [jobs.read_ok(X.null_path(m, n)) for n in C.null_nets()] for m in MAIN}
    rate = {m: statistics.mean(r["raw"]["XFQ"] for r in nul[m]) for m in MAIN}
    fd = {(m, r): P.fdp(tab, "fresh2", m, r)[0] for m in MAIN for r in ("XFQ", "IN_Q", "C")}
    rows = [[NAME[m], f(a[m]["b"]), f(b[m]["b"]), f(a[m]["a"]), mark(a[m], gain(a[m])), mark(b[m], gain(b[m])),
             " / ".join(f(fd[(m, r)], 2) for r in ("XFQ", "IN_Q", "C")), f(rate[m])] for m in MAIN]
    table("crossfit.tex", ["Detector", "Base", "$\\mathsf{C}$", "$\\mathsf{X}$", "$\\mathsf{X}-$base [95\\% CI]",
                           "$\\mathsf{X}-\\mathsf{C}$ [95\\% CI]", "FDP $\\mathsf{X}$ / in-sample / $\\mathsf{C}$", "Null rate $\\mathsf{X}$"], rows)
    mac("xnullmax", f(max(rate.values())))
    mac("xup", str(sum(v["class"] == "hơn" for v in a.values()))), mac("xdown", str(sum(v["class"] == "kém" for v in a.values())))
    mac("xworseC", str(sum(v["class"] == "kém" for v in b.values())))
    mac("xBigclam", sgn(a["bigclam"]["diff"]))
    mac("xCloabs", f(-max(v["diff"] for v in b.values()))), mac("xChiabs", f(-min(v["diff"] for v in b.values())))
    dg = json.loads((X.OUT / "diag.json").read_text(encoding="utf-8"))
    own = [100 * v["holds_own"] / v["false"] for v in dg["methods"].values()]
    mac("xdiagnets", str(len(dg["nets"]))), mac("xownlo", f(min(own), 0)), mac("xownhi", f(max(own), 0))
    mac("xownall", f(100 * sum(v["holds_own"] for v in dg["methods"].values()) / sum(v["false"] for v in dg["methods"].values()), 0))
    mac("xfdplo", f(min(fd[(m, "XFQ")] for m in MAIN), 2)), mac("xfdphi", f(max(fd[(m, "XFQ")] for m in MAIN), 2))


def figures(e, c, nulls):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, grid = "#257de0", "#f47230", "#333333", "#d9d9d9"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": ink, "xtick.color": ink,
                         "ytick.color": ink})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    y = np.arange(len(MAIN))[::-1]
    ax = axes[0]
    for k, (res, col, mk, lab, dy) in enumerate(((e, blue, "o", "fixed $t=0.5$ ($\\mathsf{E}$)", 0.13),
                                                  (c, orange, "s", "calibrated ($\\mathsf{C}$)", -0.13))):
        d = np.array([res[m]["diff"] for m in MAIN])
        lo = np.array([res[m]["ci"][0] for m in MAIN])
        hi = np.array([res[m]["ci"][1] for m in MAIN])
        ax.errorbar(d, y + dy, xerr=[d - lo, hi - d], fmt=mk, color=col, ms=5, lw=1.5, capsize=0, label=lab)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(y, [NAME[m] for m in MAIN])
    ax.set_xlabel("ONMI gain over the detector's cover (Fresh2)")
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.set_axisbelow(True)
    ax = axes[1]
    for res_rule, col, mk, lab, dy in (("E", blue, "o", "$\\mathsf{E}$", 0.13), ("C", orange, "s", "$\\mathsf{C}$", -0.13)):
        vals = [statistics.mean(r["rules"][res_rule]["nodes"] for r in nulls[("Ftwo", m)]) for m in MAIN]
        ax.scatter(vals, y + dy, color=col, marker=mk, s=28, label=lab, zorder=3)
    ax.axvline(0.05, color="#999999", lw=0.8, ls="--")
    ax.text(0.052, y[0] + 0.45, "criterion 0.05", fontsize=7, color="#666666", va="center")
    ax.set_yticks(y, [""] * len(MAIN))
    ax.set_xlabel("False-addition rate on CCM null graphs")
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.set_axisbelow(True)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "calibration.pdf")
    fig.savefig(FIG / "calibration.png", dpi=200)


def main():
    for d in (TAB, FIG):
        d.mkdir(parents=True, exist_ok=True)
    mac("tE", "0.5"), mac("qE", "0.316"), mac("alphaC", "0.025"), mac("nullmax", "0.05")
    tabs = {"layer": load_csv(L.OUT / "scores.csv"), "layer_fresh": load_csv(F.OUT / "scores.csv"),
            "calib": load_csv(C.OUT / "scores.csv")}
    cbp = S.RESULTS / "explore" / "calib_bench" / "scores.csv"
    if cbp.exists():
        tabs["calib_bench"] = {k[:2] + ("C",) + k[3:]: v for k, v in load_csv(cbp).items()}
    addonly()
    fixed_rule(tabs)
    nulls = null_rates()
    e, c = calibrated(tabs, nulls)
    ablation(tabs)
    protein(tabs)
    bench_c(tabs)
    more(tabs)
    cost(tabs)
    post = P._load()
    baselines(post)
    real(post)
    crossfit(post)
    figures(e, c, nulls)
    (OUT / "numbers.tex").write_text("".join("\\newcommand{\\%s}{%s}\n" % kv for kv in sorted(MACROS.items())),
                                     encoding="utf-8")
    print("Đã ghi %s: %d macro, %d bảng" % (OUT, len(MACROS), len(list(TAB.glob("*.tex")))))


if __name__ == "__main__":
    main()
