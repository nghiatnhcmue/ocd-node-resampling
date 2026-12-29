# Hình của gói 4 đến 7, đọc từ g4.json đến g7.json và CSV; kiểu vẽ lấy từ q1_fig: python3 -m experiments.q1_fig2
from __future__ import annotations

import csv
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from experiments import q1_common as Q
from experiments.q1_fig import AQUA, BLUE, GRAY, GRID, INK, NAME, ORANGE, SOFT, dot, load, save

LOOK = (("FN", "FN của bài", BLUE, "s", -0.2), ("NR", "NR", ORANGE, "o", 0.0), ("FT13", "FT-1.3", AQUA, "D", 0.2))
vn = lambda x, n=2: ("%.*f" % (n, x)).replace(".", ",")


def head(fig, title, note, ncol=3, y=0.915, handles=None):
    fig.suptitle(title, x=0.012, y=0.985, ha="left", fontsize=12, fontweight="bold")
    if ncol:
        fig.legend(handles=handles, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y), handletextpad=0.2) if handles else \
            fig.legend(loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y), handletextpad=0.2)
    fig.text(0.012, 0.015, note, color=SOFT, fontsize=8)


def rows_of(ax, names):
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    for i in range(len(names) - 1):
        ax.axhline(i + 0.5, color=GRID, lw=0.8)


# gói 4: bốn mạng protein
def g4():
    J = load("g4.json")
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.1), sharey=True)
    for r, lab, col, mk, off in LOOK:
        ys = [i + off for i in range(6)]
        dot(ax[0], [J["scores"]["cyc2008|onmi|" + m][r] - J["scores"]["cyc2008|onmi|" + m]["base"] for m in Q.MAIN], ys, col, mk, label=lab)
        dot(ax[1], [J["far"]["pn0.2|%s|%s" % (m, r)]["mean"] for m in Q.MAIN], ys, col, mk)
    ax[0].axvline(0, color=SOFT, lw=1)
    ax[1].axvline(0.05, color=SOFT, lw=1, ls=":")
    rows_of(ax[0], [NAME[m] for m in Q.MAIN])
    ax[1].grid(axis="y", visible=False)
    for i in range(5):
        ax[1].axhline(i + 0.5, color=GRID, lw=0.8)
    ax[0].set_title("Hiệu ONMI so với phủ gốc (CYC2008)")
    ax[1].set_title("FAR khi 20% đỉnh là null")
    ax[1].set_xlim(-0.003, 0.07)
    head(fig, "Trên mạng protein, bước thêm chỉ có lợi rõ với SLPA và DANMF", "Trung bình 4 mạng: Gavin, Krogan core, Krogan extended, Collins. Vạch chấm: FAR = 0,05.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.87))
    save(fig, "g4_ppi.png")


# gói 5: tỉ lệ rút lại
def g5_ratio():
    J = load("g5.json")["ratio"]
    x, name = [10, 20, 33, 50], ("10%", "20%", "33%", "50%")
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0))
    at = lambda m, r, k: J["phủ hết|%s|%s" % (m, r)][k]
    show = ({"infomap": (ORANGE, "o"), "danmf": (BLUE, "s"), "clusterone": (AQUA, "D")}, {"slpa": (ORANGE, "o"), "oslom": (BLUE, "s"), "clusterone": (AQUA, "D")})
    for a, f, hot in ((ax[0], lambda m, r: at(m, r, "onmi") - at(m, "20%", "onmi"), show[0]), (ax[1], lambda m, r: at(m, r, "far_max"), show[1])):
        for m in Q.MAIN:
            y = [f(m, r) for r in name]
            col, mk = hot.get(m, (GRAY, None))
            a.plot(x, y, color=col, lw=2 if mk else 1.2, marker=mk, ms=7, mec="white", mew=1.2, zorder=4 if mk else 2)
            if mk:
                a.annotate(NAME[m], (50, y[-1]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5, fontweight="bold")
        a.set_xticks(x, name)
        a.set_xlim(8, 64)
        a.grid(axis="x", visible=False)
        a.set_xlabel("tỉ lệ đỉnh rút lại mỗi lượt")
    ax[1].axhline(0.05, color=SOFT, lw=1, ls=":")
    ax[1].set_ylim(0, 0.17)
    ax[0].set_title("Hiệu ONMI so với 20%")
    ax[1].set_title("FAR của đồ thị cao nhất (null 20%)")
    head(fig, "Rút lại 10% hay 20% gần như nhau; từ 33% trở lên thì có thuật toán xấu đi rõ",
         "25 mạng, 25 đồ thị null, 3 lần chia. Đường xám: các thuật toán còn lại. Vạch chấm: FAR = 0,05.", ncol=0)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "g5_ti_le.png")


# gói 5: FDP trên lưới (µt; µw), gạch chân ô có ONMI giảm
def g5_map():
    M = load("g5.json")["map"]
    V = (0.1, 0.2, 0.3, 0.4, 0.5)
    cmap = LinearSegmentedColormap.from_list("cam", ["#fdf3ee", "#f9b592", "#f47230", "#a8400c"])
    fig, axs = plt.subplots(2, 3, figsize=(9.8, 8.3), sharex=True, sharey=True)
    for ax, m in zip(axs.flat, Q.MAIN):
        for i, t in enumerate(V):
            for j, w in enumerate(V):
                c = M["%s|%g|%g" % (m, t, w)]
                z = c["fdp"]
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fc="#f2f2f2" if z is None else cmap(z), ec="none"))
                ax.text(j, i, "–" if z is None else vn(z), ha="center", va="center", fontsize=9, color="white" if z is not None and z > 0.7 else INK)
                if c["gain"] < -0.0005:
                    ax.plot([j + 0.32], [i - 0.33], marker="v", ms=5, color=INK, mec="white", mew=0.6)
        ax.plot([v for k in range(5) for v in (k + 0.5, k + 0.5)][:-1], [-0.5] + [v for k in range(4) for v in (k + 0.5, k + 0.5)], color=INK, lw=1.6)
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(4.5, -0.5)
        ax.set_xticks(range(5), [vn(v, 1) for v in V])
        ax.set_yticks(range(5), [vn(v, 1) for v in V])
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(NAME[m])
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("µt")
    for ax in axs[1]:
        ax.set_xlabel("µw")
    head(fig, "NR thêm sai nhiều khi µw lớn hơn µt (phía trên đường bậc thang)",
         "Số trong ô: FDP phần thêm của NR, gộp 3 mạng mỗi ô, nên chỉ mô tả. Tam giác đen: ONMI giảm so với phủ gốc. Dấu –: không thêm gì. Trên đường bậc thang: µw > µt.", ncol=0)
    fig.tight_layout(rect=(0, 0.035, 1, 0.95), h_pad=2.2)
    save(fig, "g5_ban_do.png")


# gói 6: tổng thời gian NR theo N
def g6_time():
    J = load("g6.json")["scale"]
    N = ("1.000", "5.000", "10.000")
    x = [1000, 5000, 10000]
    fig, axs = plt.subplots(2, 3, figsize=(9.8, 6.0), sharex=True, sharey=True)
    for ax, m in zip(axs.flat, Q.MAIN):
        at = lambda mode, k: [J[n + "|" + m][mode][k] for n in N]
        for y, col, mk, lab in ((at("seq", "total"), ORANGE, "o", "NR, 1 nhân"), (at("par5", "total"), BLUE, "s", "NR, 5 nhân"), (at("seq", "base"), GRAY, "D", "chỉ thuật toán gốc")):
            ax.plot(x, y, color=col, lw=2, marker=mk, ms=7, mec="white", mew=1.2, label=lab if ax is axs[0, 0] else None)
        for v, col, dy in ((at("seq", "total")[-1], INK, 5), (at("par5", "total")[-1], INK, -5)):
            ax.annotate("%.0f s" % v if v < 600 else "%.0f phút" % (v / 60), (10000, v), xytext=(6, dy if at("seq", "total")[-1] / at("par5", "total")[-1] < 2.3 else 0),
                        textcoords="offset points", va="center", fontsize=8, color=col)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xticks(x, N)
        ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1.000"])
        ax.set_xlim(800, 19000)
        ax.grid(axis="x", visible=False)
        ax.set_title(NAME[m])
    for ax in axs[:, 0]:
        ax.set_ylabel("giây (thang log)")
    for ax in axs[1]:
        ax.set_xlabel("số đỉnh N (thang log)")
    head(fig, "5 nhân giúp NR nhanh hơn 1,6 đến 2,7 lần; ở 10.000 đỉnh tốn từ 42 giây đến 19 phút", "Trung vị 3 mạng mỗi cỡ, bộ chấm nhanh, LFR µ = 0,3. Tổng thời gian gồm thuật toán gốc, chấm điểm và 5 lượt hiệu chỉnh.", y=0.95)
    fig.tight_layout(rect=(0, 0.035, 1, 0.92))
    save(fig, "g6_thoi_gian.png")


# gói 6: FAR theo cỡ mạng, null 20%
def g6_far():
    J, R = load("g6.json")["far"], defaultdict(list)
    from bench import jobs
    from experiments import explore_final as FN
    for m in Q.MAIN:
        for n in FN.extra_nets("fresh3", "pn0.2"):
            r = jobs.read_ok(FN.path("pn0.2", "fresh3", m, n))
            R[m].append((r["rates"]["D"]["F_nodes"], r["rates"]["C"]["F_nodes"]))
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    look = (("N = 1.000", GRAY, "D", -0.2), ("N = 5.000", BLUE, "s", 0.0), ("N = 10.000", ORANGE, "o", 0.2))
    for ax, k, rule in ((axs[0], 0, "NR"), (axs[1], 1, "FN")):
        for lab, col, mk, off in look:
            size = lab[4:]
            if size == "1.000":
                v = [Q.mean(x[k] for x in R[m]) for m in Q.MAIN]
            elif "%s|pn0.2|oslom|%s" % (size, rule) in J:
                v = [J["%s|pn0.2|%s|%s" % (size, m, rule)]["mean"] for m in Q.MAIN]
            else:
                continue
            dot(ax, v, [i + off for i in range(6)], col, mk, label=lab if ax is axs[0] else None)
        ax.axvline(0.05, color=SOFT, lw=1, ls=":")
        ax.set_xlim(-0.004, 0.17)
        rows_of(ax, [NAME[m] for m in Q.MAIN])
    axs[0].set_title("NR")
    axs[1].set_title("FN của bài (không chạy ở 10.000)")
    head(fig, "NR giữ FAR trung bình dưới 0,05 ở cả ba cỡ mạng; ở 5.000 đỉnh FN vượt mức này với 4/6 thuật toán", "FAR trung bình khi 20% đỉnh là null; 25, 6 và 3 mạng theo cỡ. Vạch chấm: FAR = 0,05.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.87))
    save(fig, "g6_far.png")


# gói 7: cổng thích nghi trên fresh4
def g7():
    A = defaultdict(list)
    reg = lambda n: tuple(float(n.split(k)[1].split("_")[0]) for k in ("_mut", "_muw"))
    for r in csv.DictReader((Q.OUT / "scores_g7_held.csv").open(encoding="utf-8")):
        if r["kind"] == "net":
            t, w = reg(r["net_id"])
            A[w > t, r["method"], r["rule"]].append((r["net_id"], float(r["fdp"] or 0), float(r["onmi"])))
    base = {(h, m): {n: o for n, _, o in A[h, m, "base"]} for h in (True, False) for m in Q.MAIN}
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 4.1), sharey=True)
    for r, lab, col, mk, off in (("NR", "NR", GRAY, "o", -0.14), ("GATE", "NR có cổng", ORANGE, "D", 0.14)):
        ys = [i + off for i in range(6)]
        dot(ax[0], [Q.mean(f for _, f, _ in A[True, m, r]) for m in Q.MAIN], ys, col, mk, label=lab)
        for a, h in ((ax[1], True), (ax[2], False)):
            dot(a, [Q.mean(o - base[h, m][n] for n, _, o in A[h, m, r]) for m in Q.MAIN], ys, col, mk)
    for a in ax:
        rows_of(a, [NAME[m] for m in Q.MAIN])
    ax[0].set_xlim(-0.03, 1)
    ax[0].set_title("FDP, µw > µt")
    ax[1].set_title("Hiệu ONMI, µw > µt")
    ax[2].set_title("Hiệu ONMI, µw ≤ µt")
    for a in ax[1:]:
        a.axvline(0, color=SOFT, lw=1)
    head(fig, "Cổng sửa được OSLOM, SLPA, BigCLAM khi µw > µt và không đổi gì ở các ô khác",
         "Dữ liệu giữ riêng fresh4: 40 mạng có µw > µt, 60 mạng còn lại. Hiệu ONMI tính so với phủ gốc. FDP trung bình theo mạng, bằng 0 khi không thêm gì.", ncol=2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.87))
    save(fig, "g7_cong.png")


if __name__ == "__main__":
    for f in (g4, g5_ratio, g5_map, g6_time, g6_far, g7):
        f()
