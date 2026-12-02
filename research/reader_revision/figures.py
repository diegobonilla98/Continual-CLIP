import json

import matplotlib.pyplot as plt
import numpy as np

from research.reader_diagnosis.cube import TABLES
from research.reader_revision.datasets import ROOT, mapped_mpi3d


PAPER = ROOT / "paper"


def task_example():
    plan = json.loads((ROOT / "mpi_probe_sources.json").read_bytes())["blocks"][0]
    pixels, _ = mapped_mpi3d()
    sampled = np.asarray(plan["rows"][8])
    labels = TABLES[150]
    fig, grid = plt.subplots(2, 4, figsize=(7.1, 3.2), layout="constrained")
    for cell, ax in enumerate(grid.ravel()):
        ax.imshow(pixels[sampled[cell]], interpolation="nearest")
        status = "Reserved" if cell in (0, 7) else "Available"
        color = "#AF4D26" if status == "Reserved" else "#1F536A"
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.7)
        ax.set_title(f"{cell:03b}   {status}", fontsize=9, color=color)
        ax.set_xlabel("Positive" if labels[cell] else "Negative", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(PAPER / "single_image_cells.pdf", metadata={"Title": "Single-image Boolean cells on MPI3D"}
                )
    plt.close(fig)


def stronger_baselines():
    record = json.loads((ROOT / "structure.json").read_bytes())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, layout="constrained")
    methods = ("full", "npn", "degree", "zero")
    colors = ("#0072B2", "#2B8C68", "#785D9B", "#696F75")
    for ax, contrast, title in zip(axes, ("interaction", "weighting"),
                                   ("A  Adaptive bank vs interaction ridge", "B  Adaptive vs equal weights")):
        for index, (method, color) in enumerate(zip(methods, colors)):
            scores = [100*record["contrasts"][contrast]["scores"][encoder]["all"][method]["mae"]
                      for encoder in ("siglip", "clip", "hand")]
            ax.bar(np.arange(3)+(index-1.5)*.19, scores, width=.17, color=color,
                   label=("Exact table", "12 symmetry classes", "Maximum order", "Predict zero")[index])
        ax.set(title=title, xticks=range(3), xticklabels=("SigLIP", "CLIP", "Handcrafted"), ylim=(0,12.8))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Prediction mean absolute error (pp)")
    axes[1].legend(frameon=False, loc="upper left", fontsize=7.6)
    fig.savefig(PAPER / "structural_controls.pdf", metadata={"Title": "Exact and structural predictors on Food-101"})
    plt.close(fig)


def main():
    plt.switch_backend("Agg")
    plt.rcParams["pdf.fonttype"] = 42
    PAPER.mkdir(exist_ok=True)
    task_example()
    stronger_baselines()


if __name__ == "__main__":
    main()
