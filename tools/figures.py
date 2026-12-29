# Draws the procedure diagram and the ONMI-change plot from results/paper/summary.json into results/paper/figures/.
#   python3 -m tools.figures
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8.5, "mathtext.fontset": "dejavuserif"})
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper" / "figures"
J = json.load(open(ROOT / "results" / "paper" / "summary.json", encoding="utf-8"))
NAME = {"oslom": "OSLOM", "clusterone": "ClusterONE", "infomap": "Infomap", "slpa": "SLPA", "bigclam": "BigCLAM", "danmf": "DANMF"}
BLUE, RUST, INK, SOFT = "#2a78d6", "#b4491d", "#1f1f1f", "#8a8a8a"
OUT.mkdir(parents=True, exist_ok=True)


def flow():
    f, ax = plt.subplots(figsize=(6.6, 2.35))
    ax.set_xlim(-0.5, 100.5); ax.set_ylim(0.5, 34); ax.axis("off")

    def box(x, y, w, h, t, fill="white", edge=INK, lw=0.9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fill, ec=edge, lw=lw))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.7, color=INK, linespacing=1.25)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK, shrinkA=0, shrinkB=0, mutation_scale=9))

    y1, h = 24, 9
    box(0, y1, 13, h, "Graph $G$")
    box(19, y1, 15, h, "Algorithm $A$")
    box(40, y1, 24, h, "Scores $\\sigma(u,C)$ of all\nnodes $u$ outside $C$")
    box(70, y1, 30, h, "Add $u$ to $C$ if $\\sigma(u,C)\\geq t^*$", fill="#e8f0fb", edge=BLUE, lw=1.4)
    for a, b in ((13, 19), (34, 40), (64, 70)):
        arrow((a, y1 + h / 2), (b, y1 + h / 2))
    y2 = 4
    ax.add_patch(FancyBboxPatch((0, y2 - 2.6), 64, h + 5.2, boxstyle="round,pad=0,rounding_size=1.1", fc="none", ec=SOFT, lw=0.8, ls=(0, (4, 3))))
    box(1.5, y2, 20.5, h, "Resample edges of\nfold $F_k$ from CCM", fill="#f4f4f4")
    box(26, y2, 13.5, h, "Algorithm $A$", fill="#f4f4f4")
    box(44, y2, 18.5, h, "Highest score of\neach node in $F_k$", fill="#f4f4f4")
    box(70, y2, 30, h, "Threshold $t^*$ reached by at\nmost fraction $\\alpha$ of null nodes", fill="#f4f4f4")
    arrow((22, y2 + h / 2), (26, y2 + h / 2)); arrow((39.5, y2 + h / 2), (44, y2 + h / 2)); arrow((64, y2 + h / 2), (70, y2 + h / 2))
    arrow((6.5, y1), (6.5, y2 + h)); arrow((85, y2 + h), (85, y1))
    ax.text(62.6, y2 + h + 3.6, "repeated for $k = 1,\\ldots,5$", ha="right", va="bottom", fontsize=6.7, color="#555555", style="italic")
    f.savefig(OUT / "flow.png", dpi=200, bbox_inches="tight", pad_inches=0.03)


def gains():
    f, axs = plt.subplots(1, 2, figsize=(6.6, 2.55), sharey=True, gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.06})
    M = J["main"]
    for ax, ds, title in zip(axs, ("fresh3", "ego_tw"), ("LFR (100 networks)", "Twitter (100 networks)")):
        T = J["sets"][ds]["tests"]
        for k, m in enumerate(M):
            for fam, key, dy, c, mk, fc in (("H1", "%s|D|base" % m, -0.17, BLUE, "o", BLUE), ("H5", "%s|R_D|OSLOM_R" % m, 0.17, RUST, "s", "white")):
                v = T[fam][key]
                ax.plot(v["ci"], [k + dy] * 2, color=c, lw=1.5, solid_capstyle="round", zorder=2)
                ax.plot(v["diff"], k + dy, mk, ms=5.2, mfc=fc, mec=c, mew=1.3, zorder=3)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=9, loc="left", pad=5)
        ax.set_yticks(range(len(M)), [NAME[m] for m in M])
        ax.set_ylim(len(M) - 0.45, -0.55)
        ax.grid(axis="x", color="#e3e3e3", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0, labelsize=8.5)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _, ds=ds: ("%+.2f" if ds == "fresh3" else "%+.3f") % x if abs(x) > 1e-9 else "0"))
    axs[1].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.005))
    f.supxlabel("Change in mean ONMI (95% bootstrap CI)", fontsize=8.5, y=-0.04)
    h = [plt.Line2D([], [], color=BLUE, marker="o", ms=5.2, lw=1.5, mfc=BLUE), plt.Line2D([], [], color=RUST, marker="s", ms=5.2, lw=1.5, mfc="white", mew=1.3)]
    f.legend(h, ["NR vs. Base", "OSLOM-R + NR vs. OSLOM-R"], loc="upper center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.07))
    f.savefig(OUT / "gains.png", dpi=200, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    flow()
    gains()
