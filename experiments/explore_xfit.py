# E27 (PLAN_E27.md): cross-fitting theo đỉnh cho lớp xác nhận. Đỉnh chia K phần; với phần F, thuật toán chạy trên G − F, rồi
# mỗi u ∈ F được kiểm định với các cộng đồng tìm thấy bằng chính các cạnh của u (không tham gia việc tìm cộng đồng).
#   python3 -m experiments.explore_xfit run
#   python3 -m experiments.explore_xfit score
#   python3 -m experiments.explore_xfit report      ghi results/explore/E27.md
#   python3 -m experiments.explore_xfit diag        nguồn của mức thêm sai (sau khi xem kết quả), ghi xfit/diag.json
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys

import numpy as np

import settings as S
from bench import datasets, jobs, stats
from experiments import explore_audit, explore_calib as CAL, explore_layer as L, explore_post as P

OUT = S.RESULTS / "explore" / "xfit"
MD = S.RESULTS / "explore" / "E27.md"
DS = "fresh2"
MAIN = P.MAIN
FOLDS = 5
FOLD_SEED = 2700
Q = 0.05
MATCH = 0.5
NULL_MAX = 0.05
# XFQ: p cross-fit, BH theo đỉnh q 0,05 (quy tắc chính); XF: p cross-fit, điểm và ngưỡng của E (≥ 0,5);
# IN_Q: như XFQ nhưng p tính trên phủ của chính đồ thị đầy đủ (dùng dữ liệu hai lần)
RULES = ("XFQ", "XF", "IN_Q")


def path(method, rule, net_id):
    return OUT / "raw" / method / rule / ("%s.json" % net_id)


def null_path(method, net_id):
    return OUT / "null" / method / ("%s.json" % net_id)


def detect_without(g, method, fold):
    import networkx as nx
    import dotccm
    sub = g.subgraph(set(g) - fold).copy()
    sub.remove_nodes_from([u for u in list(sub) if sub.degree(u) == 0])
    back = sorted(sub)
    sub = dotccm.canonical_graph(nx.relabel_nodes(sub, {u: i for i, u in enumerate(back)}))
    return [{back[u] for u in c} for c in explore_audit.detect(method, sub)]


# p của các đỉnh trong rows với từng cộng đồng (như cpoisson.node_core_pvalues, chỉ tính các hàng cần)
def pvalues(g, model, law, kept, rows):
    from dotccm import cpoisson
    T, _, member = cpoisson.pair_stats(g, kept, model)
    PV = np.ones(T.shape)
    idx = [np.array(sorted(model.idx[v] for v in c), dtype=int) for c in kept]
    cells = [(i, j) for i in rows for j in np.nonzero(T[i] > 0)[0] if model.s[i] > 0]
    if cells:
        prm = [cpoisson._pair_params(model, i, idx[j]) for i, j in cells]
        r, c = np.array([i for i, _ in cells]), np.array([j for _, j in cells])
        PV[r, c] = cpoisson.cp_tails(T[r, c], [a for a, _ in prm], [b for _, b in prm], law)
    return PV, member


# origin (nếu có): (u, j) → cộng đồng của G − F đã dẫn tới mức thêm đó và phần F
def crossfit(g, cover, method, origin=None):
    from dotccm import competitive, cpoisson
    from dotccm.ccm import CCM
    n = g.number_of_nodes()
    model = CCM(g)
    law = cpoisson.make_law(g, model, "gamma")
    keep = [j for j, c in enumerate(cover) if 2 <= len(c) <= n / 2]
    adds = {r: set() for r in RULES}
    if keep:
        PV, member = pvalues(g, model, law, [cover[j] for j in keep], range(n))
        hit = (competitive.bh_adjusted(PV, member) <= Q) & ~member
        adds["IN_Q"] = {(int(model.nodes[i]), keep[j]) for i, j in zip(*np.nonzero(hit))}
    order = np.random.default_rng(FOLD_SEED).permutation(n)
    info = []
    raw = {r: set() for r in ("XFQ", "XF")}
    for k in range(FOLDS):
        rows = np.sort(order[k::FOLDS])
        fold = {model.nodes[i] for i in rows}
        rec = {"fold": k, "discoveries": 0, "unmatched": 0}
        info.append(rec)
        try:
            found = detect_without(g, method, fold)
        except Exception as e:
            rec["detector_error"] = "%s: %s" % (type(e).__name__, e)
            continue
        kept = [c for c in found if 2 <= len(c) <= n / 2]
        rec["K"], rec["kept"] = len(found), len(kept)
        if not kept:
            continue
        PV, member = pvalues(g, model, law, kept, rows)
        share = competitive.shares(g, model, kept)[1]
        adj = np.ones(PV.shape)
        adj[rows] = competitive.bh_adjusted(PV[rows], member[rows])
        hits = {"XFQ": adj <= Q, "XF": competitive.scores(adj, share) >= CAL.T_MIN}
        # cộng đồng của G − F ứng với cộng đồng nào của phủ gốc (Jaccard ngoài F ≥ 0,5)
        match = []
        for c in kept:
            js = [(len(c & (cover[j] - fold)) / len(c | (cover[j] - fold)), -j) for j in keep]
            best = max(js, default=(0.0, 0))
            match.append(-best[1] if best[0] >= MATCH else None)
        for r, hit in hits.items():
            for i, j in zip(*np.nonzero(hit)):
                u = int(model.nodes[i])
                raw[r].add(u)
                if r == "XFQ":
                    rec["discoveries"] += 1
                    rec["unmatched"] += match[j] is None
                if match[j] is not None and u not in cover[match[j]]:
                    adds[r].add((u, match[j]))
                    if origin is not None and r == "XFQ":
                        origin.setdefault((u, match[j]), (kept[j], fold))
    return {r: sorted(a) for r, a in adds.items()}, info, {r: len(x) / n for r, x in raw.items()}


def run_net(net_id, method):
    S.preload_native_libs()
    import dotccm
    g0, truth = datasets.load(DS, net_id)
    g = dotccm.canonical_graph(g0)
    tr = [set(c) for c in truth]
    cover = [set(c) for c in jobs.read_ok(P.src_path(DS, method, net_id))["cover"]]
    t0 = jobs.clock()
    adds, info, _ = crossfit(g, cover, method)
    sec = jobs.clock() - t0
    for r in RULES:
        fin = [set(c) for c in cover]
        for u, j in adds[r]:
            fin[j].add(u)
        graded, wrong = P.false_adds(tr, cover, adds[r])
        jobs.write_json(path(method, r, net_id), {
            "status": "ok", "dataset": DS, "net_id": net_id, "method": method, "rule": r, "cover": [sorted(c) for c in fin],
            "added": len(adds[r]), "added_labelled": graded, "false_adds": wrong, "K": len(cover), "seconds": sec,
            "folds": info if r == "XFQ" else None})
    S.check_local_modules()
    print("[DONE] %s %s %s" % (net_id, method, {r: len(a) for r, a in adds.items()}))


# nodes: tỉ lệ đỉnh được thêm vào phủ gốc; raw: tỉ lệ đỉnh có phát hiện trước khi ghép với phủ gốc
def run_null(net_id, method):
    S.preload_native_libs()
    import dotccm
    h = CAL.null_of(dotccm.canonical_graph(datasets.load(DS, net_id)[0]), CAL.NULL_SEED)
    rec = {"status": "ok", "net_id": net_id, "method": method, "seed": CAL.NULL_SEED}
    try:
        cover = explore_audit.detect(method, h)
    except Exception as e:
        cover, rec["detector_error"] = [], "%s: %s" % (type(e).__name__, e)
    adds, info, raw = crossfit(h, cover, method)
    rec.update({"K": len(cover), "folds": info, "raw": raw,
                "nodes": {r: len({u for u, _ in a}) / h.number_of_nodes() for r, a in adds.items()}})
    S.check_local_modules()
    jobs.write_json(null_path(method, net_id), rec)
    print("[DONE] null %s %s %s" % (net_id, method, rec["nodes"]))


def run(a):
    todo = [("null", n, m) for n in CAL.null_nets() for m in MAIN if not jobs.read_ok(null_path(m, n))]
    todo += [("net", d["net_id"], m) for d in datasets.list_networks(DS) for m in MAIN
             if not all(jobs.read_ok(path(m, r, d["net_id"])) for r in RULES)]

    def failed(job, rc, seconds):
        jobs.failure(null_path(job[2], job[1]) if job[0] == "null" else path(job[2], "XFQ", job[1]), rc, seconds, a.time_limit,
                     net_id=job[1], method=job[2])
    jobs.run("experiments.explore_xfit", todo, workers=a.workers, name="explore_xfit", time_limit=a.time_limit, on_fail=failed,
             log_of=lambda j: S.LOGS / "explore" / "xfit" / ("%s_%s_%s.log" % j))


def score(a):
    js = [(DS, m, r, d["net_id"], str(path(m, r, d["net_id"]))) for m in MAIN for r in RULES
          for d in datasets.list_networks(DS) if jobs.read_ok(path(m, r, d["net_id"]))]
    rows = P.score_all(L.score_one, js, a.workers)
    for r in rows:
        r["added_labelled"] = jobs.read_ok(path(r["method"], r["rule"], r["net_id"]))["added_labelled"]
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with (OUT / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("Đã ghi %d dòng, %d không ok" % (len(rows), sum(r["status"] != "ok" for r in rows)))


# mức thêm sai (u, C) của XFQ: cộng đồng C' tìm trên G − F có chứa ít nhất nửa một cộng đồng thật của u không (ngoài F)
def diag(a):
    S.preload_native_libs()
    import dotccm
    nets = [d["net_id"] for d in datasets.list_networks(DS)][::9]
    out = {"nets": nets, "methods": {}}
    for m in MAIN:
        n_false = n_own = n_add = 0
        for n in nets:
            g0, truth = datasets.load(DS, n)
            tr = [set(c) for c in truth]
            cover = [set(c) for c in jobs.read_ok(P.src_path(DS, m, n))["cover"]]
            origin = {}
            adds = crossfit(dotccm.canonical_graph(g0), cover, m, origin)[0]["XFQ"]
            fin = [set(c) for c in cover]
            for u, j in adds:
                fin[j].add(u)
            if [sorted(c) for c in fin] != jobs.read_ok(path(m, "XFQ", n))["cover"]:
                raise RuntimeError("không trùng tệp đã lưu: %s %s" % (m, n))
            for (u, j), (c, fold) in origin.items():
                n_add += 1
                if u in max(tr, key=lambda t: len(t & cover[j])):
                    continue
                n_false += 1
                n_own += max(len(c & (t - fold)) / max(1, len(t - fold)) for t in tr if u in t) >= 0.5
        out["methods"][m] = {"added": n_add, "false": n_false, "holds_own": n_own}
        print(m, out["methods"][m], flush=True)
    (OUT / "diag.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def report():
    L.BOOT_SEED = 2027
    with (OUT / "scores.csv").open(encoding="utf-8") as fh:
        tab = {(r["dataset"], r["method"], r["rule"], r["net_id"]): r for r in csv.DictReader(fh) if r["status"] == "ok"}
    tab.update({k: r for k, r in P._load().items() if k[0] == DS and k[2] in ("base", "E", "C")})
    nul = {m: [r for n in CAL.null_nets() if (r := jobs.read_ok(null_path(m, n)))] for m in MAIN}
    cols = ("base", "IN_Q", "E", "C", "XF", "XFQ")
    R = ["# E27: cross-fitting theo đỉnh cho lớp xác nhận (fresh2)", "", "Sinh bằng `python3 -m experiments.explore_xfit report`. Kế "
         "hoạch: `PLAN_E27.md`. %d phần, phủ gốc và null như E22/E24." % FOLDS, "", "## ONMI-MGH trung bình", "",
         "| Thuật toán | mạng | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for m in MAIN:
        R.append("| %s | %d | %s |" % (m, sum(k[1] == m and k[2] == "XFQ" for k in tab),
                                      " | ".join(P.f(P.mean_of(tab, DS, m, r, "onmi_mgh")) for r in cols)))
    R += ["", "## FDP thêm / thêm mỗi mạng", "", "| Thuật toán | " + " | ".join(cols[1:]) + " |", "|" + "---|" * len(cols)]
    for m in MAIN:
        R.append("| %s | %s |" % (m, " | ".join("%s / %.1f" % (P.f(x[0], 3), x[1]) for x in (P.fdp(tab, DS, m, r) for r in cols[1:]))))
    R += ["", "## Null (tỉ lệ đỉnh bị thêm, trung bình (lớn nhất); \"trước ghép\": đỉnh có phát hiện với cộng đồng của G − F)", "",
          "| Thuật toán | đồ thị | IN_Q | XF | XFQ | XF trước ghép | XFQ trước ghép | phần có cộng đồng xét |", "|" + "---|" * 8]
    worst = {}
    for m in MAIN:
        rs = nul[m]
        if not rs:
            continue
        cell = lambda k, r: "%.3f (%.3f)" % (statistics.mean(x[k][r] for x in rs), max(x[k][r] for x in rs))
        worst[m] = statistics.mean(x["raw"]["XFQ"] for x in rs)
        R.append("| %s | %d | %s | %s | %s | %s | %s | %d/%d |" % (
            m, len(rs), cell("nodes", "IN_Q"), cell("nodes", "XF"), cell("nodes", "XFQ"), cell("raw", "XF"), cell("raw", "XFQ"),
            sum(f.get("kept", 0) > 0 for x in rs for f in x["folds"]), FOLDS * len(rs)))
    un = []
    for m in MAIN:
        fs = [f for d in datasets.list_networks(DS) if (r := jobs.read_ok(path(m, "XFQ", d["net_id"]))) for f in r["folds"]]
        t = sum(f["discoveries"] for f in fs)
        un.append("%s %.2f" % (m, sum(f["unmatched"] for f in fs) / t if t else 0.0))
    R += ["", "Tỉ lệ phát hiện của XFQ không ghép được với phủ gốc: " + ", ".join(un) + ".", ""]
    prim = P.classify({(m, "XFQ − gốc"): P.pair(tab, DS, m, "XFQ", "base") for m in MAIN})
    R += ["## Chính: XFQ − gốc (BH trên 6)", ""] + P.test_table(prim, list(prim)) + [""]
    sec = P.classify({(m, "XFQ − C"): P.pair(tab, DS, m, "XFQ", "C") for m in MAIN})
    R += ["## So với C (BH trên 6)", ""] + P.test_table(sec, list(sec)) + [""]
    xf = {(m, "XF − %s" % b): P.pair(tab, DS, m, "XF", b) for b in ("C", "E") for m in MAIN}
    R += ["## Mô tả: XF (p không hiệu chỉnh)", ""] + P.test_table(xf, list(xf)) + [""]
    n_of = lambda res, c: sum(1 for v in res.values() if v and v["class"] == c)
    valid = len(worst) == len(MAIN) and all(v <= NULL_MAX for v in worst.values())
    useful = n_of(prim, "hơn") >= 3 and n_of(prim, "kém") == 0
    R += ["## Quyết định theo kế hoạch", "",
          "- Hợp lệ trên null (trước ghép, trung bình ≤ 0,05 ở 6/6): %s (lớn nhất %.3f)" % ("đạt" if valid else "không đạt", max(worst.values())),
          "- Có ích (XFQ hơn gốc ≥ 3/6, không kém): %s (hơn %d, kém %d)" % ("đạt" if useful else "không đạt", n_of(prim, "hơn"), n_of(prim, "kém")),
          "- Thay được C (đạt cả hai và không kém C ở thuật toán nào): %s (hơn C %d, kém C %d)" % (
              "đạt" if valid and useful and n_of(sec, "kém") == 0 else "không đạt", n_of(sec, "hơn"), n_of(sec, "kém")), ""]
    MD.write_text("\n".join(R), encoding="utf-8")
    print("Đã ghi", MD)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "report", "diag"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--time-limit", type=int, default=21600)
    a = ap.parse_args(argv)
    {"run": run, "score": score, "diag": diag, "report": lambda _: report()}[a.cmd](a)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "one":
        (run_null if sys.argv[2] == "null" else run_net)(*sys.argv[3:])
    else:
        main()
