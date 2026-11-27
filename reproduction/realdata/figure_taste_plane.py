"""The taste-plane figure of README.md (not a figure of the paper): the displayed articles of the eight target
categories on the two directions of the fitted truth's interaction, with the arrow of each category's readers.

    python3 figure_taste_plane.py data/mind_small_prepared_glove.npz mind_small.npz data/mind_setup_D16.npz OUT

writes OUT.png.  With Theta* = U S V' (rank 2), an article m and a user x have the coordinates a = S^(1/2) U' m and
b = S^(1/2) V' x, so that the interaction m' Theta* x is the inner product a' b.  Each panel shows one category: the
regions holding 50% and 90% of its displays (the displayed pairs of the eligible K = 10 impressions), the region holding
90% of all displays (dashed), its mean (+), and the arrow of its readers (their mean user vector minus that of all
users, in the b coordinates).  The inner product of the + and the arrow is the target's interaction part (ort_k)."""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyArrow
from matplotlib.legend_handler import HandlerPatch
import mind

prep_path, raw_path, setup_path, out = sys.argv[1:5]
D = 16
CATS = ("news", "lifestyle", "sports", "finance", "foodanddrink", "entertainment", "travel", "health")
NAMES = {"news": "News", "lifestyle": "Lifestyle", "sports": "Sports", "finance": "Finance",
         "foodanddrink": "Food and drink", "entertainment": "Entertainment", "travel": "Travel", "health": "Health"}
BLUE, GRAY, INK = "#2a78d6", "#52514e", "#1a1a19"
DARK, LIGHT = "#b9b8b3", "#e3e2de"               # the regions holding 50% and 90% of a category's displays
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ececea", "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "axes.unicode_minus": True})

setup = np.load(setup_path, allow_pickle=True)
catnames = list(np.load(raw_path, allow_pickle=True)["cats"])
data = mind.load(prep_path, D, setup)

# the coordinates
U, s, Vt = np.linalg.svd(setup["truth_Theta"])
Ua = U[:, :2] * np.sqrt(s[:2])                         # a = Ua' m
Vb = Vt[:2].T * np.sqrt(s[:2])                         # b = Vb' x

# the displayed pairs of the eligible K = 10 impressions
pairs = np.flatnonzero(data["eligible_K10"][data["c_imp"]])
news = data["c_news"][pairs]
a = data["M"][news] @ Ua
cat = data["news_cat"][news]

# the readers' arrows from the targets' loadings (setup_mind.targets): the x block of "or_k" is x_k - x_bar, the mean
# user vector of the category's readers minus that of all users
A, names = setup["target_A"], list(setup["target_names"])
arrow = {k: A[names.index("or_" + k)][3 + D:3 + 2 * D] @ Vb for k in CATS}

edges = np.linspace(-2.0, 2.0, 81)
mid = (edges[:-1] + edges[1:]) / 2


def regions(points):
    """The points' smoothed counts on the grid, and the levels above which 90% and 50% of them lie."""
    counts = np.histogram2d(points[:, 0], points[:, 1], bins=[edges, edges])[0]
    dens = gaussian_filter(counts, 2.0)
    v = np.sort(dens.ravel())[::-1]
    cum = np.cumsum(v) / v.sum()
    return dens, v[np.searchsorted(cum, 0.9)], v[np.searchsorted(cum, 0.5)]


def arrow_key(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    """The legend key of the readers' arrow."""
    return FancyArrow(0, height / 2, width, 0, width=0.12 * height, head_width=0.6 * height, head_length=0.3 * width,
                      length_includes_head=True, color=BLUE)


W, H = 6.5, 4.2
fig = plt.figure(figsize=(W, H))
dens_all, l90_all, _ = regions(a)
side, gap = 1.38, 0.12
for i, k in enumerate(CATS):
    row, col = divmod(i, 4)
    ax = fig.add_axes([(0.5 + col * (side + gap)) / W, (2.55 - row * (side + 0.32)) / H, side / W, side / H])
    ak = a[cat == catnames.index(k)]
    dens, l90, l50 = regions(ak)
    ax.contourf(mid, mid, dens.T, levels=[l90, l50, dens.max() + 1], colors=[LIGHT, DARK])
    ax.contour(mid, mid, dens_all.T, levels=[l90_all], colors=[GRAY], linewidths=0.6, linestyles="--")
    ax.plot(*ak.mean(0), marker="+", color=INK, ms=5, mew=0.9, ls="none")
    ax.annotate("", xy=arrow[k], xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2, mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    if col == 0:
        ax.set_ylabel("Direction 2")
    else:
        ax.set_yticklabels([])
    if row == 1:
        ax.set_xlabel("Direction 1")
    else:
        ax.set_xticklabels([])
    ax.set_title(NAMES[k], pad=3)
    print("%-14s mean (%+.3f, %+.3f)  arrow (%+.3f, %+.3f)  inner product %.3f"
          % (k, *ak.mean(0), *arrow[k], ak.mean(0) @ arrow[k]))
handles = [Patch(color=DARK, label="50% of displays"), Patch(color=LIGHT, label="90% of displays"),
           Line2D([], [], color=GRAY, lw=0.6, ls="--", label="All categories, 90%"),
           Line2D([], [], color=INK, marker="+", ms=5, mew=0.9, ls="none", label="Category mean"),
           FancyArrow(0, 0, 1, 0, color=BLUE, label="Readers of the category")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5, columnspacing=1.0,
           handlelength=1.4, handletextpad=0.4, handler_map={FancyArrow: HandlerPatch(patch_func=arrow_key)})
fig.savefig(out + ".png", dpi=300)
print("written", out + ".png")
