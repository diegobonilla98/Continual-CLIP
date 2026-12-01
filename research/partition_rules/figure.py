import json

import matplotlib.pyplot as plt
import numpy as np

from research.partition_rules.boards import ROOT, material, render


def main():
    first = json.loads((ROOT / "manifest.json").read_text())[0]["objects"]
    parts = material(first)
    results = json.loads((ROOT / "results.json").read_text())["models"]
    fig = plt.figure(figsize=(10.8, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 2.3), height_ratios=(1, .16))
    for i, state in enumerate((0, 4)):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(render(parts, state))
        ax.set_axis_off()
        ax.set_title(("Categories in rows", "Categories in columns")[i], fontsize=11)
    note = fig.add_subplot(grid[1, :2])
    note.set_axis_off()
    note.text(.5, .5, "Identical photos, colors and markers in both boards.\nOnly the category grouping changes.",
              ha="center", va="center", fontsize=9, transform=note.transAxes)
    ax = fig.add_subplot(grid[0, 2])
    methods = ["pooled_centroid", "rgb", "patch", "crop"]
    for offset, tag, color in ((-.12, "clip", "#24647a"), (.12, "siglip", "#ad502e")):
        values = np.array([results[tag]["objects"]["primary"][m]["balanced"] for m in methods])
        ax.errorbar(values[:, 0], np.arange(4) + offset,
                    xerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]],
                    fmt="o", capsize=3, color=color, label={"clip": "CLIP", "siglip": "SigLIP"}[tag])
    ax.set_yticks(range(4), ["Pooled centroid", "Pixel rule", "Patch rule", "Crop rule"])
    ax.axvline(.5, color=".55", linestyle="--", linewidth=1)
    ax.set_xlim(.3, 1)
    ax.set_xlabel("Balanced accuracy on withheld combinations")
    ax.set_title("Held-out CIFAR-10 categories", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.15)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(ROOT / "board_results.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
