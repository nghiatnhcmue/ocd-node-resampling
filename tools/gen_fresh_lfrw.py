# Sinh mạng LFR có trọng số (LFRbenchmarks/weighted_undirected) cho E10, cùng tham số với BM2 và N = 5000 của bài, seed mới.
#   python3 tools/gen_fresh_lfrw.py <benchmark> <set> [--check <tune2 dir>]
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = dict(k=20, maxk=50, beta=1.5, t1=2, t2=1, minc=15, maxc=50)
CELLS = ((0.1, 0.1), (0.3, 0.3), (0.5, 0.5), (0.5, 0.3), (0.5, 0.1))
OVER = ((0, None), (100, 2), (100, 4), (300, 2), (300, 4))
SETS = {
    "fresh_kt2": dict(N=1000, cells=CELLS, over=OVER, reps=(1, 2, 3, 4), base_seed=995500000),
    "fresh_n5000": dict(N=5000, cells=((0.3, 0.3),), over=((0, None), (500, 2)), reps=(1, 2, 3), base_seed=996500000),
    "fresh_n10000": dict(N=10000, cells=((0.3, 0.3),), over=((1000, 2),), reps=(1,), base_seed=996600000),
    # E22: lô N = 1000 thứ hai, cùng thiết kế với fresh_kt2, tiền tố seed 9991 chưa dùng
    "fresh2_kt2": dict(N=1000, cells=CELLS, over=OVER, reps=(1, 2, 3, 4), base_seed=999100000),
    # E33: thiết kế khác các bộ trước (bậc thấp hơn, cỡ cộng đồng 10-80, số mũ khác, có ô mu_w > mu_t), tiền tố seed 9992
    "fresh3_kt2": dict(N=1000, cells=((0.2, 0.2), (0.4, 0.4), (0.4, 0.2), (0.2, 0.4), (0.5, 0.5)),
                       over=((0, None), (200, 2), (200, 3), (400, 2), (400, 3)), reps=(1, 2, 3, 4), base_seed=999200000,
                       base=dict(k=15, maxk=60, beta=1.5, t1=2.5, t2=1.5, minc=10, maxc=80)),
    # gói Q1 (results/q1/PLAN_G5.md, PLAN_G7.md): lưới 5 x 5 theo (mu_t, mu_w), dữ liệu phát triển của cổng thích nghi, tiền tố seed 9993
    "grid4_kt2": dict(N=1000, cells=tuple((t, w) for t in (0.1, 0.2, 0.3, 0.4, 0.5) for w in (0.1, 0.2, 0.3, 0.4, 0.5)),
                      over=((200, 2), (400, 2), (400, 3)), reps=(1,), base_seed=999300000,
                      base=dict(k=15, maxk=60, beta=1.5, t1=2.5, t2=1.5, minc=10, maxc=80)),
    # tập giữ riêng của gói 7, chỉ sinh sau khi cổng đã khóa, hai ô mu_w > mu_t, tiền tố seed 9994
    "fresh4_kt2": dict(N=1000, cells=((0.2, 0.2), (0.4, 0.4), (0.4, 0.2), (0.2, 0.4), (0.3, 0.5)),
                       over=((0, None), (200, 2), (200, 3), (400, 2), (400, 3)), reps=(1, 2, 3, 4), base_seed=999400000,
                       base=dict(k=15, maxk=60, beta=1.5, t1=2.5, t2=1.5, minc=10, maxc=80)),
    # gói 6: thêm hai mạng N = 10000 cùng thiết kế với fresh_n10000 (bản lặp 2 và 3)
    "scale_n10000": dict(N=10000, cells=((0.3, 0.3),), over=((1000, 2),), reps=(2, 3), base_seed=996600000),
}
TRIES = 5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def args_of(N, mut, muw, on, om, base=BASE):
    a = ["-N", N, "-k", base["k"], "-maxk", base["maxk"], "-mut", mut, "-muw", muw, "-beta", base["beta"], "-t1", base["t1"],
         "-t2", base["t2"], "-minc", base["minc"], "-maxc", base["maxc"], "-on", on]
    if on:
        a += ["-om", om]
    return [str(x) for x in a]


def run(binary, argv, seed):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "time_seed.dat").write_text("%d\n" % seed)
        r = subprocess.run([str(binary)] + argv, cwd=d, capture_output=True, text=True, timeout=7200)
        out = {f: (Path(d) / f).read_bytes() for f in ("network.dat", "community.dat", "statistics.dat") if (Path(d) / f).exists()}
        return r.returncode, r.stdout[-400:], out


def convert(net, com, N):
    edges = {}
    for line in net.decode().split("\n"):
        if line.strip():
            u, v, w = line.split()
            u, v = int(u) - 1, int(v) - 1
            if u < v:
                edges[u, v] = w
            elif v < u:
                assert edges.get((v, u)) in (None, w)
                edges.setdefault((v, u), w)
    groups = {}
    for line in com.decode().split("\n"):
        if line.strip():
            u, *cs = line.split()
            for c in cs:
                groups.setdefault(int(c), []).append(int(u) - 1)
    truth = [sorted(groups[c]) for c in sorted(groups)]
    covered = {u for c in truth for u in c}
    ok = len(covered) == N and all(float(w) > 0 for w in edges.values())
    return sorted(edges.items()), truth, ok


def stem(N, mut, muw, on, om, rep):
    return "lfrw_n%d_mut%s_muw%s_on%d_om%s_seed%d" % (N, mut, muw, on, "x" if om is None else om, rep)


def generate(binary, name):
    spec = SETS[name]
    out = ROOT / "data_extra" / name
    out.mkdir(parents=True, exist_ok=False)
    nets, fails = [], []
    ordinal = 0
    for mut, muw in spec["cells"]:
        for on, om in spec["over"]:
            for rep in spec["reps"]:
                ordinal += 1
                planned = spec["base_seed"] + 100 * ordinal + rep
                s = stem(spec["N"], mut, muw, on, om, rep)
                argv = args_of(spec["N"], mut, muw, on, om, spec.get("base", BASE))
                for attempt in range(1, TRIES + 1):
                    seed = planned + 10 * (attempt - 1)
                    rc, tail, files = run(binary, argv, seed)
                    if rc == 0 and "network.dat" in files:
                        edges, truth, ok = convert(files["network.dat"], files["community.dat"], spec["N"])
                        if ok:
                            break
                    fails.append({"stem": s, "seed": seed, "rc": rc})
                else:
                    raise SystemExit("không sinh được %s" % s)
                with (out / (s + ".tsv")).open("w") as fh:
                    fh.writelines("%d\t%d\t%s\n" % (u, v, w) for (u, v), w in edges)
                (out / (s + "_gt.json")).write_text(json.dumps(truth, separators=(",", ":")))
                for f, b in files.items():
                    with gzip.GzipFile(out / ("%s_goc_%s.gz" % (s, f)), "wb", mtime=0) as fh:
                        fh.write(b)
                nets.append({"stem": s, "ordinal": ordinal, "mu_t": mut, "mu_w": muw, "on": on, "om": om, "replicate": rep,
                             "planned_seed": planned, "seed": seed, "attempt": attempt, "N": spec["N"], "lenh": " ".join(argv),
                             "n_canh": len(edges), "n_cong_dong": len(truth), "stdout_cuoi": tail})
                print(s, seed, len(edges), len(truth), flush=True)
    man = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "bo": name,
           "chuong_trinh": "LFRbenchmarks/weighted_undirected (Lancichinetti & Fortunato)",
           "nguon": "https://github.com/andrealancichinetti/LFRbenchmarks", "binary_sha256": sha(binary),
           "design": dict(spec.get("base", BASE), N=spec["N"], mu_t_mu_w=spec["cells"], on_om=spec["over"], replicates=spec["reps"],
                          base_seed=spec["base_seed"]),
           "networks": nets, "generation_failures": fails}
    (out / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    rows = sorted(p.name for p in out.iterdir() if p.is_file() and p.name != "checksums.csv")
    (out / "checksums.csv").write_text("path,sha256\n" + "".join("%s,%s\n" % (r, sha(out / r)) for r in rows))


def check(binary, folder):
    man = json.loads((Path(folder) / "MANIFEST.json").read_text())
    n = man["networks"][0]
    rc, _, files = run(binary, n["lenh"].split(), n["seed"])
    edges, truth, ok = convert(files["network.dat"], files["community.dat"], n["N"])
    ref = [tuple(x.split("\t")) for x in (Path(folder) / (n["stem"] + ".tsv")).read_text().split("\n") if x]
    same_e = [(str(u), str(v), w) for (u, v), w in edges] == ref
    gt = json.loads((Path(folder) / (n["stem"] + "_gt.json")).read_text())
    same_t = sorted(map(tuple, gt)) == sorted(map(tuple, truth))
    print(n["stem"], "cạnh trùng", same_e, "nhãn trùng", same_t, "ok", ok)
    return same_e and same_t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("set", nargs="?")
    ap.add_argument("--check")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check(Path(a.binary).resolve(), a.check) else 1)
    generate(Path(a.binary).resolve(), a.set)
