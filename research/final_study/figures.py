import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
BLUE = "#234f81"
ORANGE = "#b75421"
TEAL = "#18766c"
GREY = "#5f6368"
COHORTS = ("cifar100", "dtd")
NAMES = ("CIFAR-100", "DTD")


def data(path):
    return json.loads(path.read_bytes())


def save(fig, name):
    fig.savefig(ROOT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def performance(results):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=True, layout="constrained")
    method = (
        ("tables", "Factorized truth tables", TEAL, "D"),
        ("weighted", "Support-weighted bank", BLUE, "o"),
        ("joint", "Joint ridge kernel", ORANGE, "^"),
        ("exemplar", "RBF exemplar vote", GREY, "s"),
    )
    for ax, dataset, title in zip(axes, COHORTS, NAMES):
        results_cohort = results[dataset]
        for key, label, color, marker in method:
            ax.plot(range(4), np.array(results_cohort["means"]["siglip." + key])*100,
                    color=color, marker=marker, markersize=4, label=label)
        ax.set(title=title, xlabel="Labeled pairs per sign", xticks=range(4),
               xticklabels=results_cohort["shots"], ylim=(47, 100))
        ax.axhline(50, linestyle=":", color="#777777", linewidth=.8)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Balanced accuracy (%)")
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, labels, frameon=False, loc="lower right", fontsize=7.6, labelspacing=.24)
    save(fig, "figure_learning")


def effects(results):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.42), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": [1.32, 1]})
    for ax, k, subtitle in zip(axes, (("clip_vs_hand", "siglip_vs_hand", "clip_vs_random", "siglip_vs_random"),
                                    ("select_clip", "select_siglip", "crossed_clip", "crossed_siglip")),
                               ("Changing scoring features", "Changing kernel weights only")):
        for i, (dataset, color, marker) in enumerate(zip(COHORTS, (BLUE, ORANGE), ("o", "s"))):
            values = [results[dataset]["contrasts"][key] for key in k]
            x = np.array([v["mean"][2] for v in values])*100
            bounds = np.array([v["intervals"][2] for v in values]).T *100
            ax.errorbar(x, np.arange(4)+(i-.5)*.24, xerr=np.array([x-bounds[0], bounds[1]-x]),
                        fmt=marker, markersize=4, capsize=2, color=color, label=NAMES[i])
        ax.set(title=subtitle, xlabel="Accuracy gain (percentage points)", yticks=range(4), ylim=(3.6, -.6))
        ax.grid(axis="x", alpha=.25)
    axes[0].set_xlim(13, 35)
    axes[1].set_xlim(0, 9.5)
    labels = [("CLIP vs. hand", "SigLIP vs. hand", "CLIP vs. random", "SigLIP vs. random"),
              ("CLIP vs. uniform", "SigLIP vs. uniform", "CLIP vs. hand selector", "SigLIP vs. hand selector")]
    for ax, names in zip(axes, labels):
        for i, name in enumerate(names):
            ax.text(.025, i+.37, name, va="top", fontsize=7.2, transform=ax.get_yaxis_transform())
        ax.tick_params(axis="y", left=False, labelleft=False)
    axes[1].legend(frameon=False, loc="upper right", fontsize=7.5, borderaxespad=.2)
    save(fig, "figure_effects")


def intervention(bridge, growth):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.56), layout="constrained",
                                gridspec_kw={"width_ratios": [1.25, 1]})
    methods = ("uniform", "random", "hand", "clip", "siglip")
    for d, (dataset, color) in enumerate(zip(COHORTS, (BLUE, ORANGE))):
        values = [100 * bridge[dataset]["results"][method]["query_accuracy"] for method in methods]
        a.plot(np.arange(len(methods))+(d-.5)*.16, values, linestyle="none", marker=("o", "s")[d], markersize=5, label=NAMES[d], color=color)
    a.set(title="One additional teaching label", ylabel="Diagonal accuracy (%)", ylim=(48,100),
          xticks=range(len(methods)), xticklabels=("Uniform","Random\nvision","Hand","CLIP","SigLIP"))
    a.legend(frameon=False, fontsize=8, loc="upper left")
    for row in growth["drivers"].values():
        b.plot([0, 1], [100*row["old_catalog"], 100*row["expanded_old"]], color="#94979b",
               marker="o", markersize=3, linewidth=.9)
    means = [100*np.mean([row[k] for row in growth["drivers"].values()]) for k in ("old_catalog", "expanded_old")]
    b.plot([0, 1], means, color=TEAL, marker="D", linewidth=2)
    for i, value in enumerate(means):
        b.annotate(f"{value:.1f}%", (i, value), xytext=(0, 6), textcoords="offset points", ha="center",
                   color=TEAL, fontsize=8, weight="bold")
    b.set(title="Same queries after catalog growth", ylabel="Old-program accuracy (%)", ylim=(79,102),
          xticks=(0,1), xticklabels=("1,296","9,072"), xlim=(-.28,1.28), xlabel="Candidate programs")
    for axis in (a, b):
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    save(fig, "figure_intervention")


def main():
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.right":False,
                         "axes.spines.top":False,"axes.titleweight":"bold","pdf.fonttype":42})
    estimates = data(ROOT / "results.json")
    performance(estimates)
    effects(estimates)
    intervention(data(ROOT / "bridge_results.json"), data(ROOT.parent / "temporal_orbits" / "growth_results.json"))


if __name__ == "__main__":
    main()
