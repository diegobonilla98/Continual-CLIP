import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
BLUE = "#214f79"
ORANGE = "#b45120"
TEAL = "#187269"
GRAY = "#6b7176"
ORDER = ("pair_parity","gated","majority","exact_one","directed","triple_parity","mixed")
NAMES = ("Pair parity","Gated parity","Majority","Exactly one","Directed pair","Triple parity","Mixed AND/OR")


def read(name):
    return json.loads((ROOT / f"{name}.json").read_bytes())


def save(fig, name):
    fig.savefig(ROOT / f"figure_{name}.pdf",bbox_inches="tight")
    plt.close(fig)


def transfer():
    result = read("results")
    labels = ("All relations",*NAMES)
    rows = [result["contrasts"][k]["siglip"] for k in ("relational",*ORDER)]
    x = np.array([row["mean"]*100 for row in rows])
    interval = np.array([row["interval"] for row in rows]).T*100
    fig,ax = plt.subplots(figsize=(6.4,3.55),layout="constrained")
    y = np.arange(len(labels))
    ax.errorbar(x,y,xerr=[x-interval[0],interval[1]-x],color=BLUE,fmt="o",capsize=2,markersize=4)
    ax.axvline(0,color=GRAY,lw=.9)
    ax.axvline(2,color=ORANGE,ls="--",lw=.9,label="Prespecified effect size")
    ax.set(yticks=y,yticklabels=labels,ylim=(len(labels)-.6,-.6),
           xlabel="Gain over development-selected interaction ridge (percentage points)")
    ax.legend(frameon=False,loc="lower right",fontsize=8)
    ax.grid(axis="x",alpha=.22)
    save(fig,"family_effects")


def grammar():
    results = read("grammar_results").get("summary")
    fig,axes = plt.subplots(1,2,figsize=(6.45,3.3),sharey=True,layout="constrained")
    names = (("siglip","Weighted bank",BLUE),("interaction_0.03","Interaction ridge",GRAY),
             ("siglip_grammar","Visual grammar",TEAL),("oracle_uniform","Category oracle",ORANGE))
    for ax,scope,title in zip(axes,("withheld","balanced"),("Two withheld cells","All eight cells")):
        for i,(tag,label,color) in enumerate(names):
            vals = [results[name][tag][scope]*100 for name in ORDER]
            ax.scatter(vals,np.arange(len(vals))+(i-1.5)*.16,label=label,color=color,marker=("o","^","D","s")[i],s=17)
        ax.axvline(50,color=GRAY,ls=":",lw=.8)
        ax.set(title=title,xlabel="Accuracy (%)",xlim=(0,103),yticks=np.arange(len(NAMES)),yticklabels=NAMES,
               ylim=(len(NAMES)-.55,-.55))
        ax.grid(axis="x",alpha=.2)
    axes[1].legend(frameon=False,loc="lower left",fontsize=7)
    save(fig,"grammar")


def main():
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.right":False,
                         "axes.spines.top":False,"pdf.fonttype":42})
    transfer()
    grammar()


if __name__ == "__main__":
    main()
