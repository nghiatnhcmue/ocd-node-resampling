# Gói 4 (results/q1/PLAN_G4.md): bốn mạng protein có trọng số (Gavin, Krogan core, Krogan extended, Collins), nhãn CYC2008, MIPS, SGD.
#   python3 -m experiments.q1_ppi run | dot | score | report
from __future__ import annotations

import settings as S

import argparse
import re
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bench import datasets, jobs
from experiments import (explore_calib as CAL, explore_final as FN, explore_post as P, explore_refine as RF, q1_common as Q, q1_ext as X,
                         q2_supplement as Q2)

DS = "test3"
OUT = Q.OUT / "raw" / "g4"
SCORES = Q.OUT / "scores_g4.csv"
BOOTS = Q.OUT / "boot_g4.csv"
KEYS = ("C", "PRAW_C", "BH_ONLY", "COMP_ONLY", "JOINT", "FRAC_C", "LFM")
FOLD = {"NR": "C", "RAWP": "PRAW_C", "NR_BH": "BH_ONLY", "NR_COMP": "COMP_ONLY", "NR_JOINT": "JOINT", "FRAC": "FRAC_C"}
KEY = dict(FOLD, FT05="C", FT13="C", FN="C", FN_DROP="C", FN5="C", FN5_DROP="C", FIT="LFM", R_D="C")
REPS = {"net": 1, "null": 5, "pn0.2": 10}
DOT_REPS = {"net": 1, "null": 1, "pn0.2": 2}
FN_RUNS = 5
GOLDS = Q2.GOLDS
METRICS = ("onmi", "omega", "onf1", "f1", "mmr", "acc", "frac")
LABEL = {"onmi": "ONMI", "omega": "Omega", "onf1": "ONF1", "f1": "Avg F1", "mmr": "MMR", "acc": "Acc", "frac": "Frac"}
SHOW = ("base", "NR", "FT13", "FN", "FN_DROP", "RAWP", "NR_BH", "NR_JOINT", "FRAC", "FIT", "CAS_ADD", "OSLOM_R", "R_D")
NAME = {"base": "gốc", "FT13": "FT-1.3", "FT05": "FT-0.5", "FN": "FN", "FN_DROP": "FN (bỏ lượt rỗng)", "FN5": "FN α=0,02 B=5", "FN5_DROP": "FN α=0,02 B=5 (bỏ lượt rỗng)",
        "NR_BH": "NR-BH", "NR_COMP": "NR-COMP", "NR_JOINT": "NR-Joint", "CAS_ADD": "CAS+", "OSLOM_R": "OSLOM-R", "R_D": "OSLOM-R+NR", "R_D_total": "OSLOM-R+NR (tính cả bước tinh chỉnh)"}
PAIRS = (("NR", "base"), ("NR", "FT13"), ("NR", "FN"), ("NR", "FN_DROP"), ("NR_JOINT", "NR"))
BOOT = 2000
SHORT = {"gavin2006": "Gavin", "krogan2006_core": "Krogan core", "krogan2006_extended": "Krogan extended", "collins2007": "Collins"}


def nets():
    return [d["net_id"] for d in datasets.list_networks(DS)]


def path(kind, net, method, rep):
    return OUT / kind / method / ("%s_r%s.json" % (net, rep))


def run_one(kind, net, method, rep):
    S.preload_native_libs()
    if method == "dotccm":
        return run_dot(kind, net, rep)
    t0 = jobs.clock()
    g, _, F = Q2.ppi_graph(kind, DS, net, rep)
    cover, err, impl = X.detect(method, g)
    if err and kind == "net":
        raise RuntimeError(err)
    ref = FN.refine(g, cover)
    base, base_ref = X.score(g, cover, keys=KEYS), X.score(g, ref)
    runs, runs_ref = {k: [] for k in FOLD}, []
    info = []
    for mask, h in X.parts(g):
        fc, ferr, fi = X.detect(method, h)
        sc = X.score(h, fc, mask, KEYS)
        sr = X.score(h, FN.refine(h, fc), mask)
        top = lambda s, k: [float(v) for v in s[k].max(1)[mask] if np.isfinite(v)] if s else []
        for r, k in FOLD.items():
            runs[r].append({"size": int(mask.sum()), "kept": len(sc["keep"]) if sc else 0, "tops": top(sc, k)})
        runs_ref.append({"size": int(mask.sum()), "kept": len(sr["keep"]) if sr else 0, "tops": top(sr, "C")})
        info.append({"K": len(fc), "kept": runs["NR"][-1]["kept"], "error": ferr, "impl": fi})
    full = []
    for b in range(FN_RUNS):
        h = CAL.null_of(g, CAL.CAL_SEEDS[0] + b)
        fc, ferr, _ = X.detect(method, h)
        sc = X.score(h, fc)
        full.append({"size": len(h), "kept": len(sc["keep"]) if sc else 0, "tops": Q.tops_of(sc), "error": ferr})
    fl = P.floors()
    th = {r: Q.threshold(v, FN.ALPHA, "drop", fl["FRAC_C"] if r == "FRAC" else Q.FLOOR) for r, v in runs.items()}
    th["R_D"] = Q.threshold(runs_ref, FN.ALPHA, "drop")
    th["FN"], th["FN_DROP"] = (Q.threshold(full[:2], CAL.ALPHA, p) for p in ("count", "drop"))
    th["FN5"], th["FN5_DROP"] = (Q.threshold(full, FN.ALPHA, p) for p in ("count", "drop"))
    th["FT05"], th["FT13"], th["FIT"] = Q.FLOOR, FN.Q05, 0.5
    adds = {r: Q.adds_at(base_ref if r == "R_D" else base, t, KEY[r]) for r, t in th.items()}
    rec = {"status": "ok", "kind": kind, "net_id": net, "method": method, "rep": int(rep), "n": len(g), "m": g.number_of_edges(),
           "cover": [sorted(c) for c in cover], "ref": [sorted(c) for c in ref], "error": err, "impl": impl, "folds": info,
           "fn_kept": [x["kept"] for x in full], "thresholds": {r: Q.fin(t) for r, t in th.items()}, "adds": adds, "gate": X.mixing(g, cover)}
    if F is not None:
        done = {r: Q.with_adds(ref if r == "R_D" else cover, a) for r, a in adds.items()}
        done.update(extra_covers(g, cover, ref))
        rec["rates"] = {r: FN.count_up(ref if r == "R_D" else cover, c, F) for r, c in done.items()}
        rec["rates"]["R_D_total"] = FN.count_up(cover, done["R_D"], F)
    rec["seconds"] = jobs.clock() - t0
    S.check_local_modules()
    X.save(path(kind, net, method, rep), rec)
    print("[DONE]", kind, net, method, rep, "%.0f s" % rec["seconds"], flush=True)


def extra_covers(g, cover, ref):
    tau = jobs.read_ok(RF.TAU_FILE)
    out = {"OSLOM_R": ref, "CAS": [], "CAS_ADD": []}
    if cover:
        tab = RF.nief(g, cover)
        out["CAS"] = RF.cas(g, cover, tau["CAS"], tab)
        out["CAS_ADD"] = [a | b for a, b in zip(cover, RF.cas(g, cover, tau["CAS_ADD"], tab))]
    return out


# DOT-CCM, bốn cấu hình như gói 1, cấu hình v3 không đổi
def run_dot(kind, net, rep):
    from experiments import q1_dotccm as D
    t_all = jobs.clock()
    g, _, F = Q2.ppi_graph(kind, DS, net, rep)
    cfg = D.config()
    covers, p2, t1, t2 = D.dot(g, cfg)
    runs = {b: [] for b in D.BASES}
    for mask, h in X.parts(g):
        fc, _, _, _ = D.dot(h, cfg)
        for b in D.BASES:
            sc = Q.fast_scores(h, fc[b], rows=mask)
            runs[b].append({"size": int(mask.sum()), "kept": len(sc["keep"]) if sc else 0, "tops": Q.tops_of(sc, mask)})
    th = {b: Q.threshold(runs[b], FN.ALPHA, "drop") for b in D.BASES}
    nr = {b: Q.adds_at(Q.fast_scores(g, covers[b]), th[b]) for b in D.BASES}
    done = {"P1": covers["P1"], "FULL": covers["FULL"], "P1_NR": Q.with_adds(covers["P1"], nr["P1"]), "FULL_NR": Q.with_adds(covers["FULL"], nr["FULL"])}
    rec = {"status": "ok", "kind": kind, "net_id": net, "method": "dotccm", "rep": int(rep), "n": len(g), "cover": [sorted(c) for c in covers["P1"]],
           "phase2_adds": p2, "nr_adds": nr, "thresholds": {b: Q.fin(t) for b, t in th.items()}, "seconds": {"phase1": t1, "phase2": t2, "total": jobs.clock() - t_all}}
    if F is not None:
        rec["rates"] = {c: {"add": FN.count_up(covers["P1"], x, F), "multi": D.multi(x, F)} for c, x in done.items()}
        for b in D.BASES:
            rec["rates"][b + "_NR"]["step"] = len({u for u, _ in nr[b] if u in F}) / len(F)
    X.save(path(kind, net, "dotccm", rep), rec)
    print("[DONE]", kind, net, "dotccm", rep, "%.0f s" % rec["seconds"]["total"], flush=True)


def all_jobs(dot):
    ms, reps = (("dotccm",), DOT_REPS) if dot else (Q.MAIN, REPS)
    return [(k, n, m, r) for k in reps for r in range(reps[k]) for n in nets() for m in ms]


def run(a, dot=False):
    todo = [j for j in all_jobs(dot) if not jobs.read_ok(path(*j))]
    X.stop_if(X.run_jobs("experiments.q1_ppi", todo, lambda j: path(*j), "q1_g4_dot" if dot else "q1_g4", a.workers,
                         lambda j: S.LOGS / "q1" / "g4" / ("%s.log" % "_".join(j)),
                         # một cây DOT-CCM trên Krogan extended cần 2,2 GB: tối đa 2 việc cùng lúc
                         heavy=lambda j: dot and j[1] == "krogan2006_extended", large_workers=2))


# ---------------------------------------------------------------- chấm
def covers_of(g, rec):
    cover = [set(c) for c in rec["cover"]]
    if rec["method"] == "dotccm":
        full = Q.with_adds(cover, rec["phase2_adds"])
        return {"P1": (cover, cover, []), "FULL": (full, cover, rec["phase2_adds"]), "P1_NR": (Q.with_adds(cover, rec["nr_adds"]["P1"]), cover, rec["nr_adds"]["P1"]),
                "FULL_NR": (Q.with_adds(full, rec["nr_adds"]["FULL"]), full, rec["nr_adds"]["FULL"])}
    ref = [set(c) for c in rec["ref"]]
    out = {"base": (cover, cover, [])}
    for r, a in rec["adds"].items():
        b = ref if r == "R_D" else cover
        out[r] = (Q.with_adds(b, a), b, a)
    for r, c in extra_covers(g, cover, ref).items():
        out[r] = ([x for x in c if x], None, None)
    return out


# đóng góp của từng phức hợp vào ONMI (MGH), MMR, Frac, để bootstrap theo phức hợp mà không phải ghép lại.
# ONMI đúng bằng cdlib khi trọng số đều bằng 1; MMR giữ phép ghép một-một của toàn bộ phức hợp
class Boot:
    def __init__(self, pred, truth):
        from scipy.optimize import linear_sum_assignment
        from bench import metrics
        lab = sorted(set().union(*truth))
        at = {u: i for i, u in enumerate(lab)}
        X_ = lambda cs: np.array([[u in c for u in lab] for c in cs], dtype=float).reshape(len(cs), len(at))
        p = [c for c in (set(c) & set(lab) for c in pred) if len(c) >= 2]
        self.hy = self._h(np.array([len(c) for c in truth]) / len(lab))
        q = metrics.restrict(pred, truth)
        W = np.array([[metrics._overlap_score(r, x) for x in q] for r in truth]).reshape(len(truth), len(q))
        self.frac = (W.max(1) > metrics.FRAC_THRESHOLD).astype(float) if q else np.zeros(len(truth))
        self.mmr = np.zeros(len(truth))
        if q:
            i, j = linear_sum_assignment(-W)
            self.mmr[i] = W[i, j]
        self.ok = bool(p)
        if p:
            A, B, n = X_(p), X_(truth), len(lab)
            d = A @ B.T
            sa, sb = A.sum(1)[:, None], B.sum(1)[None, :]
            c, b = sa - d, sb - d
            a = n - d - b - c
            e = lambda x: self._e(x / n)
            joint = e(a) + e(b) + e(c) + e(d)
            good = e(a) + e(d) > e(b) + e(c)
            self.hx = self._h(sa[:, 0] / n)
            self.xy = np.where(good, joint - self.hy[None, :], self.hx[:, None])
            self.yx = np.where(good, joint - self.hx[:, None], self.hy[None, :]).min(0)

    @staticmethod
    def _e(p):
        return np.where(p > 0, -p * np.log2(np.where(p > 0, p, 1.0)), 0.0)

    @classmethod
    def _h(cls, p):
        return cls._e(p) + cls._e(1 - p)

    def at(self, w):
        out = {"mmr": float(self.mmr @ w / w.sum()), "frac": float(self.frac @ w / w.sum()), "onmi": 0.0}
        if self.ok:
            HX, HY = self.hx.sum(), float(self.hy @ w)
            out["onmi"] = float(0.5 * (HX - self.xy[:, w > 0].min(1).sum() + HY - float(self.yx @ w)) / max(HX, HY))
        return out


def _score(job):
    from bench import metrics
    net, method = job
    S.preload_native_libs()
    rec = jobs.read_ok(path("net", net, method, 0))
    if not rec:
        return [], []
    g = Q2.ppi_graph("net", DS, net, 0)[0]
    cs = covers_of(g, rec)
    rows, boots = [], []
    for gold, truth in Q2.golds(DS, net).items():
        seen, B = {}, {}
        for r, (cover, base, adds) in cs.items():
            sig = frozenset((i, frozenset(c)) for i, c in enumerate(cover))
            if sig not in seen:
                s = metrics.evaluate(DS, g, cover, truth) if cover else {}
                cx = metrics.complex_scores(metrics.restrict(cover, truth), truth)
                seen[sig] = {**{k: s.get("labeled_" + v, 0.0) for k, v in (("onmi", "onmi_mgh"), ("omega", "omega"), ("onf1", "onf1"), ("f1", "f1"))},
                             "mmr": cx["mmr"], "acc": cx["acc"], "frac": cx["frac"], "K": len(cover)}
                B[sig] = Boot(cover, truth)
                full = B[sig].at(np.ones(len(truth)))
                for k in full:  # kiểm tra: không bootstrap thì phải bằng độ đo gốc
                    assert abs(full[k] - seen[sig][k]) < 1e-9, (net, method, gold, r, k, full[k], seen[sig][k])
            row = {"net_id": net, "method": method, "gold": gold, "rule": r, **seen[sig]}
            if adds is not None:
                graded, wrong = P.false_adds(truth, base, adds) if adds else (0, 0)
                row.update(added=len(adds), graded=graded, false_adds=wrong)
            rows.append(row)
        pairs = [("FULL", "P1"), ("P1_NR", "P1"), ("FULL_NR", "FULL"), ("P1_NR", "FULL")] if method == "dotccm" else PAIRS
        sig = {r: frozenset((i, frozenset(c)) for i, c in enumerate(x[0])) for r, x in cs.items()}
        rng = np.random.default_rng([2070, nets().index(net), GOLDS.index(gold)])  # cùng mẫu bootstrap cho mọi thuật toán và quy tắc
        need = {sig[r] for p in pairs for r in p}
        val = {s: [] for s in need}
        for _ in range(BOOT):
            w = np.bincount(rng.integers(0, len(truth), len(truth)), minlength=len(truth)).astype(float)
            for s in need:
                val[s].append(B[s].at(w))
        for x, y in pairs:
            for k in ("onmi", "mmr", "frac"):
                d = np.array([p[k] - q[k] for p, q in zip(val[sig[x]], val[sig[y]])])
                boots.append({"net_id": net, "method": method, "gold": gold, "pair": x + "-" + y, "metric": k, "diff": seen[sig[x]][k] - seen[sig[y]][k],
                              "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))})
    return rows, boots


def score(a):
    js = [(n, m) for n in nets() for m in Q.MAIN + ("dotccm",)]
    with ProcessPoolExecutor(a.workers) as pool:
        out = list(pool.map(_score, js))
    Q.write_csv(SCORES, [r for x, _ in out for r in x])
    Q.write_csv(BOOTS, [r for _, y in out for r in y])
    print("Đã chấm gói 4: %d dòng, %d hiệu bootstrap" % (sum(len(x) for x, _ in out), sum(len(y) for _, y in out)))


# ---------------------------------------------------------------- báo cáo
def report(a):
    from experiments.q1_dotccm import WHO, NAME as DN
    rows, boots = Q.read_csv(SCORES), Q.read_csv(BOOTS)
    val = {(r["net_id"], r["method"], r["gold"], r["rule"]): r for r in rows}
    J = {"status": "ok", "scores": {}, "far": {}, "boot": {}}
    done = lambda dot: "%d/%d" % (sum(bool(jobs.read_ok(path(*j))) for j in all_jobs(dot)), len(all_jobs(dot)))
    R = ["# Gói 4: bốn mạng protein có trọng số", "", "Sinh bằng `python3 -m experiments.q1_ppi report`. Kế hoạch: `PLAN_G4.md`. Chấm trên các protein có nhãn. "
         "Bốn mạng chung nhiều protein và n = 4 nên không làm Wilcoxon; khoảng tin cậy là bootstrap theo phức hợp trong từng mạng.", "",
         "Việc xong: 6 thuật toán %s, DOT-CCM %s." % (done(False), done(True)), "", "## Mạng", ""]
    body = []
    for x in Q2.ppi_netstats(False):
        c = x["cyc2008"]
        body.append([SHORT[x["net_id"]], x["n"], x["m"], "có" if x["weighted"] else "không", c["complexes"], c["overlapping_complexes"], Q.f(c["labeled_pct"], 1), Q.f(c["multi_pct"], 1)])
    R += Q.table(["mạng", "đỉnh", "cạnh", "trọng số", "phức hợp CYC2008", "phức hợp giao nhau", "% protein có nhãn", "% có nhãn thuộc ≥ 2"], body) + [""]
    allr = [r for r in SHOW if any(v["rule"] == r for v in rows)]
    for gold in GOLDS:
        R += ["## %s%s" % (gold.upper(), " (chính)" if gold == GOLDS[0] else " (phụ)"), ""]
        for k in ("onmi", "mmr") + (("omega", "onf1", "f1", "acc", "frac") if gold == GOLDS[0] else ()):
            R += ["### %s, trung bình 4 mạng" % LABEL[k], ""]
            body = []
            for m in Q.MAIN:
                v = [Q.mean(Q.num(val[n, m, gold, r][k]) for n in nets()) for r in allr]
                J["scores"]["%s|%s|%s" % (gold, k, m)] = dict(zip(allr, v))
                body.append([WHO[m]] + [Q.f(x, 3) for x in v])
            R += Q.table(["thuật toán"] + [NAME.get(r, r) for r in allr], body) + [""]
    g0 = GOLDS[0]
    R += ["## Từng mạng, CYC2008: gốc → NR (FT-1.3)", ""]
    for k in ("onmi", "mmr"):
        R += Q.table([LABEL[k]] + [SHORT[n] for n in nets()], [[WHO[m]] + ["%s → %s (%s)" % tuple(Q.f(Q.num(val[n, m, g0, r][k]), 3) for r in ("base", "NR", "FT13")) for n in nets()]
                                                              for m in Q.MAIN]) + [""]
    R += ["## Hiệu theo từng mạng, bootstrap %d lần theo phức hợp" % BOOT, "", "Mỗi ô: số mạng (trong 4) mà khoảng 95% nằm hẳn trên 0 / hẳn dưới 0, rồi hiệu trung bình.", ""]
    for gold in GOLDS:
        body = []
        for m in Q.MAIN + ("dotccm",):
            for p in dict.fromkeys(b["pair"] for b in boots if b["method"] == m):
                row = [WHO.get(m, "DOT-CCM"), " − ".join((DN if m == "dotccm" else NAME).get(z, z) for z in p.split("-"))]
                for k in ("onmi", "mmr", "frac"):
                    bs = [b for b in boots if (b["method"], b["gold"], b["pair"], b["metric"]) == (m, gold, p, k)]
                    up, dn = sum(float(b["lo"]) > 0 for b in bs), sum(float(b["hi"]) < 0 for b in bs)
                    d = Q.mean(float(b["diff"]) for b in bs)
                    J["boot"]["%s|%s|%s|%s" % (gold, m, p, k)] = {"up": up, "down": dn, "n": len(bs), "mean": d}
                    row.append("%d/%d, %+.3f" % (up, dn, d))
                body.append(row)
        R += ["### " + gold.upper(), ""] + Q.table(["thuật toán", "hiệu"] + [LABEL[k] for k in ("onmi", "mmr", "frac")], body) + [""]
    R += ["## FDP phần thêm (gộp 4 mạng, CYC2008) và số mức thêm mỗi mạng", "", "Chỉ chấm được mức thêm của protein có nhãn. Nhãn CYC2008 không đầy đủ nên FDP là cận trên thô.", ""]
    ad = ("NR", "FT13", "FN", "FN_DROP", "RAWP", "NR_BH", "NR_JOINT", "FRAC", "FIT")
    body = []
    for m in Q.MAIN:
        row = [WHO[m]]
        for r in ad:
            rs = [val[n, m, g0, r] for n in nets()]
            gr = sum(int(x["graded"]) for x in rs)
            z = sum(int(x["false_adds"]) for x in rs) / gr if gr else None
            J["scores"]["fdp|%s|%s" % (m, r)] = z
            row.append("%s (%s)" % (Q.f(z, 2), Q.f(Q.mean(float(x["added"]) for x in rs), 0)))
        body.append(row)
    R += Q.table(["thuật toán"] + [NAME.get(r, r) for r in ad], body) + [""]
    R += ["## FAR trên đỉnh null: trung bình (lớn nhất) theo đồ thị", ""]
    fr = ("NR", "FT13", "FT05", "FN", "FN_DROP", "RAWP", "NR_JOINT", "FRAC", "FIT", "CAS_ADD", "OSLOM_R", "R_D", "R_D_total")
    for kind in ("null", "pn0.2"):
        body = []
        for m in Q.MAIN:
            rs = [r for n in nets() for i in range(REPS[kind]) if (r := jobs.read_ok(path(kind, n, m, i)))]
            row = [WHO[m], len(rs)]
            for r in fr:
                x = [z["rates"][r] for z in rs]
                J["far"]["%s|%s|%s" % (kind, m, r)] = {"mean": statistics.mean(x), "max": max(x), "n": len(x)}
                row.append("%.3f (%.3f)" % (statistics.mean(x), max(x)))
            body.append(row)
        R += ["### " + kind, ""] + Q.table(["thuật toán", "đồ thị"] + [NAME.get(r, r) for r in fr], body) + [""]
    R += ["## Tín hiệu của cổng (gói 7): µ̂w − µ̂t tính từ phủ gốc", "", "Cổng mở khi lớn hơn 0,04. Ở đây chỉ xem tín hiệu, không chấm.", ""]
    body, sig = [], {}
    for m in Q.MAIN:
        for n in nets():
            a = jobs.read_ok(path("net", n, m, 0))["gate"]
            sig[n, m] = a[1] - a[0]
        body.append([WHO[m]] + [Q.f(sig[n, m], 3) for n in nets()])
    J["gate"] = {"%s|%s" % k: v for k, v in sig.items()}
    R += Q.table(["thuật toán"] + [SHORT[n] for n in nets()], body) + ["", "Số phủ mà cổng mở: %d/%d." % (sum(v > 0.04 for v in sig.values()), len(sig)), ""]
    R += dot_section(J, val, g0)
    im = {}
    for j in all_jobs(False):
        r = jobs.read_ok(path(*j))
        if r and j[2] == "bigclam":
            for z in [r["impl"]] + [f["impl"] for f in r["folds"]]:
                im[z] = im.get(z, 0) + 1
    kind_of = Counter()
    for k, v in im.items():
        kind_of[re.sub(r"(dimensions|overlap_nodes)=\d+:?", "", k)] += v
    R += ["## Kiểm tra bản cài đặt BigCLAM", "", "; ".join("%s: %d lượt" % kv for kv in kind_of.items()), ""]
    (Q.OUT / "G4.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    jobs.write_json(Q.OUT / "g4.json", J)
    print("Đã ghi G4.md")


def dot_section(J, val, g0):
    from experiments import q1_dotccm as D
    if (nets()[0], "dotccm", g0, "P1") not in val:
        return []
    R = ["## DOT-CCM (cấu hình v3 của bài, không dùng cấu hình protein của E16), CYC2008", ""]
    body = []
    for c in D.CONFIGS:
        rs = [val[n, "dotccm", g0, c] for n in nets() if (n, "dotccm", g0, c) in val]
        v = {k: Q.mean(Q.num(r[k]) for r in rs) for k in METRICS}
        gr = sum(int(r["graded"]) for r in rs)
        J["scores"]["dotccm|" + c] = dict(v, fdp=sum(int(r["false_adds"]) for r in rs) / gr if gr else None)
        body.append([D.NAME[c], len(rs)] + [Q.f(v[k], 3) for k in METRICS] + [Q.f(J["scores"]["dotccm|" + c]["fdp"], 2), Q.f(Q.mean(float(r["added"]) for r in rs), 0)])
    R += Q.table(["cấu hình", "mạng"] + [LABEL[k] for k in METRICS] + ["FDP bước", "thêm/mạng"], body) + [""]
    body = []
    for kind in ("null", "pn0.2"):
        rs = [r for n in nets() for i in range(DOT_REPS[kind]) if (r := jobs.read_ok(path(kind, n, "dotccm", i)))]
        for c in D.CONFIGS:
            if rs:
                x, y = [r["rates"][c]["add"] for r in rs], [r["rates"][c]["multi"] for r in rs]
                J["far"]["%s|dotccm|%s" % (kind, c)] = {"mean": statistics.mean(x), "max": max(x), "n": len(x)}
                body.append([kind, D.NAME[c], len(rs), "%.3f (%.3f)" % (statistics.mean(x), max(x)), "%.3f (%.3f)" % (statistics.mean(y), max(y))])
    R += Q.table(["null", "cấu hình", "đồ thị", "FAR (so với Pha I)", "đỉnh null thuộc ≥ 2"], body) + [""]
    big = []
    for kind in ("net", "null", "pn0.2"):
        rs = [r for n in nets() for i in range(DOT_REPS[kind]) if (r := jobs.read_ok(path(kind, n, "dotccm", i)))]
        hit = [r for r in rs if max(map(len, r["cover"]), default=0) > r["n"] / 2]
        big.append("%s %d/%d%s" % (kind, len(hit), len(rs), "" if kind == "null" or not hit else " (%s)" % "; ".join(
            "%s lần %d: %d cộng đồng, lớn nhất %d/%d đỉnh" % (r["net_id"], r["rep"], len(r["cover"]), max(map(len, r["cover"])), r["n"]) for r in hit)))
    return R + ["Số đồ thị mà Pha I dồn hơn nửa số đỉnh vào một cộng đồng (cộng đồng này không được xét khi thêm): " + ", ".join(big) + ".", ""]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "dot", "score", "report"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    {"run": run, "dot": lambda a: run(a, True), "score": score, "report": report}[a.cmd](a)


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "one":
        run_one(*sys.argv[2:])
    else:
        main()
