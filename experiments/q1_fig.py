# Hình của gói 1 đến 3, đọc từ g1.json, g2.json, g3.json và CSV: python3 -m experiments.q1_fig
from __future__ import annotations

import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments import q1_common as Q

FIG = Q.OUT / "fig"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#a6a6a6"
NAME = {"oslom": "OSLOM", "clusterone": "ClusterONE", "infomap": "Infomap", "slpa": "SLPA", "bigclam": "BigCLAM", "danmf": "DANMF"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})


def load(name):
    return json.loads((Q.OUT / name).read_text())


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=160, facecolor="white")
    plt.close(fig)
    print("Đã vẽ", FIG / name)


def dot(ax, x, y, color, marker="o", **kw):
    ax.plot(x, y, ls="", marker=marker, ms=8.5, mfc=color, mec="white", mew=1.4, zorder=4, **kw)


# gói 1: hiệu ONMI so với Pha I và FDP của bước cuối, theo (µt; µw)
def g1():
    rows = list(csv.DictReader((Q.OUT / "scores_g1.csv").open(encoding="utf-8")))
    reg = Q.regime()
    on, add, bad = defaultdict(dict), defaultdict(int), defaultdict(int)
    for r in rows:
        z, c = reg[r["net_id"]], r["config"]
        on[z, c][r["net_id"]] = float(r["onmi"])
        for k in (z, "tất cả"):
            add[k, c] += int(r["graded"])
            bad[k, c] += int(r["false_adds"])
    zs = sorted({z for z, _ in on})
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
    look = (("FULL", "Pha I + II", BLUE, "s", -0.2), ("P1_NR", "Pha I + NR", ORANGE, "o", 0.0), ("FULL_NR", "Pha I + II + NR", AQUA, "D", 0.2))
    for c, lab, col, mk, off in look:
        ys = [i + off for i in range(len(zs))]
        dot(ax[0], [Q.mean(on[z, c][n] - on[z, "P1"][n] for n in on[z, c]) for z in zs], ys, col, mk, label=lab)
        dot(ax[1], [bad[z, c] / add[z, c] for z in zs], ys, col, mk)
    ax[0].axvline(0, color=SOFT, lw=1)
    ax[0].set_yticks(range(len(zs)), ["(%g; %g)" % z for z in zs])
    ax[0].invert_yaxis()
    ax[0].set_ylabel("(µt; µw) của mạng")
    ax[0].set_title("Hiệu ONMI so với Pha I")
    ax[1].set_title("FDP của bước thêm cuối")
    ax[1].set_xlim(0, 1)
    for a in ax:
        a.grid(axis="y", visible=False)
        for i in range(len(zs) - 1):
            a.axhline(i + 0.5, color=GRID, lw=0.8)
    fig.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.915), handletextpad=0.2)
    fig.suptitle("Bước thêm có lợi ở bốn ô, hại ở ô (0,2; 0,4)", x=0.012, y=0.985, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, "g1_theo_o.png")


# gói 2: ONMI theo FAR lớn nhất, B = 5, nối các α
def g2():
    P = load("g2.json")["points"]
    fig, axs = plt.subplots(2, 3, figsize=(10.2, 6.5), sharex=True)
    al = ("0.01", "0.02", "0.03", "0.05")
    for ax, m in zip(axs.flat, Q.MAIN):
        for rule, col, mk in (("FN", BLUE, "s"), ("NR", ORANGE, "o")):
            for pol, ls in (("drop", "--"), ("count", "-")):
                pt = [P["|".join((m, rule, a, "5", pol))] for a in al]
                xs, ys = [p["far"] for p in pt], [p["onmi"] for p in pt]
                ax.plot(xs, ys, color=col, lw=1.6, ls=ls, zorder=2)
                ax.plot(xs, ys, ls="", marker=mk, ms=7, mfc=col if pol == "count" else "white", mec=col, mew=1.5, zorder=3)
        ax.plot(P[m + "|FT"]["far"], P[m + "|FT"]["onmi"], ls="", marker="D", ms=8.5, mfc=AQUA, mec="white", mew=1.2, zorder=4)
        ax.axvline(0.05, color=GRAY, lw=1, ls=":", zorder=1)
        ax.set_title(NAME[m])
        ax.set_xlim(-0.004, 0.13)
        ax.margins(y=0.12)
    for ax in axs[:, 0]:
        ax.set_ylabel("ONMI trung bình")
    for ax in axs[1]:
        ax.set_xlabel("FAR lớn nhất trong ba loại null")
    h = [plt.Line2D([], [], color=BLUE, marker="s", ms=7, label="FN, tính lượt rỗng"), plt.Line2D([], [], color=BLUE, marker="s", ms=7, mfc="white", mew=1.5, ls="--", label="FN, bỏ lượt rỗng"),
         plt.Line2D([], [], color=ORANGE, marker="o", ms=7, label="NR, tính lượt rỗng"), plt.Line2D([], [], color=ORANGE, marker="o", ms=7, mfc="white", mew=1.5, ls="--", label="NR, bỏ lượt rỗng"),
         plt.Line2D([], [], color=AQUA, marker="D", ms=8, ls="", label="FT-1.3 (không chạy lại)")]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.945), fontsize=8.5, columnspacing=1.4)
    fig.suptitle("ONMI và FAR khi đổi α từ 0,01 đến 0,05 (B = 5); lên trên, sang trái là tốt hơn", x=0.012, y=0.985, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.025, 1, 0.92))
    fig.text(0.012, 0.012, "Mỗi điểm một α; ở OSLOM, ClusterONE và Infomap các điểm FN gần như trùng nhau. Trục ONMI riêng cho từng ô, không bắt đầu từ 0. Vạch chấm: FAR = 0,05.", color=SOFT, fontsize=8)
    save(fig, "g2_onmi_far.png")


# gói 3: F1 theo tỉ lệ che trên phủ nhãn thật
def g3():
    M = load("g3.json")["mean"]
    rate = ("0.1", "0.2", "0.3", "0.5")
    x = [10, 20, 30, 50]
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 4.0), sharey=True)
    f1 = lambda r, st: [M["oracle|uniform|%s|%s|%s" % (q, r, st)]["f1"] for q in rate]
    look = (("CAS", "CAS+", BLUE), ("LFM", "LFM", AQUA), ("NR", "NR", ORANGE))
    title = {"all": "Mọi mức thêm đều tính", "unassigned": "Chỉ đỉnh mất hết cộng đồng", "overlap": "Chỉ đỉnh còn cộng đồng khác"}
    for ax, st in zip(axs, title):
        for r in ("FN", "FT", "RAWP"):
            ax.plot(x, f1(r, st), color=GRAY, lw=1.2, zorder=2)
        for r in ("TOP1", "FRAC"):
            y = f1(r, st)
            if max(y) > 0:
                ax.plot(x, y, color=SOFT, lw=1.6, ls=":", zorder=2)
                ax.annotate(r, (50, y[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5)
        ends = sorted((f1(r, st)[-1], lab) for r, lab, _ in look)
        for r, lab, col in look:
            y = f1(r, st)
            ax.plot(x, y, color=col, lw=2, marker="o", ms=7, mec="white", mew=1.2, zorder=4)
            k = [l for _, l in ends].index(lab)
            low = k and ends[k][0] - ends[k - 1][0] < 0.06
            ax.annotate(lab, (50, y[-1]), xytext=(6, 5 if low else 0), textcoords="offset points", va="center", fontsize=8.5, fontweight="bold")
        ax.set_title(title[st])
        ax.set_xticks(x, ["%d%%" % v for v in x])
        ax.set_xlim(8, 60)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("tỉ lệ mức thuộc bị che")
    axs[0].set_ylabel("F1 khôi phục")
    fig.suptitle("CAS+ và LFM tìm lại nhiều hơn, nhưng thêm sai hàng trăm mức ở đỉnh không bị che", x=0.012, y=0.985, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.text(0.012, 0.015, "Phủ nền là nhãn thật, 80 mạng. Đường xám liền: FN, FT-1.3 và p thô (RAWP), gần trùng NR. TOP1 không thêm gì cho đỉnh còn cộng đồng khác.", color=SOFT, fontsize=8)
    save(fig, "g3_f1_nhan_that.png")


# gói 3: F1 trên phủ của từng thuật toán, che 30%; ô rỗng ruột là bỏ lượt rỗng, như hình gói 2
def g3_det():
    M = load("g3.json")["mean"]
    fig, ax = plt.subplots(figsize=(8.2, 4.1))
    at = lambda m, r: M["%s|uniform|0.3|%s|all" % (m, r)]["f1"]
    for i, m in enumerate(Q.MAIN):
        two = "%s|uniform|0.3|FN_count|all" % m in M
        v = [at(m, "FN"), at(m, "NR"), at(m, "FT")] + ([at(m, "FN_count"), at(m, "NR_count")] if two else [])
        ax.plot([min(v), max(v)], [i, i], color=GRID, lw=3, zorder=1)
        for r, col, mk, off in (("FN", BLUE, "s", -0.18), ("NR", ORANGE, "o", 0)):
            dot(ax, [at(m, r + "_count" if two else r)], [i + off], col, mk)
            if two:
                ax.plot([at(m, r)], [i + off], ls="", marker=mk, ms=7, mfc="white", mec=col, mew=1.5, zorder=5)
        dot(ax, [at(m, "FT")], [i + 0.18], AQUA, "D")
    ax.set_yticks(range(6), [NAME[m] for m in Q.MAIN])
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 khôi phục khi che 30%, tầng all")
    L = lambda col, mk, lab, **k: plt.Line2D([], [], color=col, marker=mk, ms=7, ls="", label=lab, **k)
    fig.legend(handles=[L(BLUE, "s", "FN, tính lượt rỗng"), L(BLUE, "s", "FN, bỏ lượt rỗng", mfc="white", mew=1.5), L(ORANGE, "o", "NR, tính lượt rỗng"),
                        L(ORANGE, "o", "NR, bỏ lượt rỗng", mfc="white", mew=1.5), L(AQUA, "D", "FT-1.3")],
               loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.93), handletextpad=0.1, columnspacing=1.2, fontsize=8)
    fig.suptitle("Kết quả của FN phụ thuộc cách xử lý lượt rỗng, NR thì ít hơn", x=0.012, y=0.985, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.text(0.012, 0.015, "Ngưỡng của gói 2: α = 0,02; B = 5. ClusterONE, BigCLAM, DANMF không có lượt rỗng nên hai cách trùng nhau.", color=SOFT, fontsize=8)
    save(fig, "g3_f1_thuat_toan.png")


if __name__ == "__main__":
    g1()
    g2()
    g3()
    g3_det()
