import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from research.reader_diagnosis.food_study import ROOT, paired_interval, write_json


PAPER = ROOT / "paper"


def mean_by_block(records, value, family=None):
    rows = [r for r in records if family in (None, r.get("family"))]
    blocks = sorted({r["block"] for r in rows})
    return [np.mean([value(r) for r in rows if r["block"] == block]) for block in blocks]


def difference(records, first, second, column):
    value = lambda row: row["accuracy"][first][column] - row["accuracy"][second][column]
    return paired_interval(mean_by_block(records, value))


def make_summary(test, cube, mechanism):
    rows = test["episodes"]
    grid = test["table_grid"]
    codes = sorted(map(int, cube["tables"]))
    trials = {code: [r for r in grid if r["code"] == code] for code in codes}
    actual = np.asarray([np.mean([r["adaptive"] - r["interaction"] for r in trials[c]]) for c in codes])
    predictions = np.asarray([cube["tables"][str(c)]["balanced"]["adaptive"] -
                              cube["tables"][str(c)]["balanced"]["interaction"] for c in codes])
    degree = np.asarray([cube["structure"][str(c)]["degree"] for c in codes])
    coarse = np.asarray([predictions[degree == d].mean() for d in degree])
    orbit = {c: cube["structure"][str(c)]["orbit"] for c in codes}
    seen_orbits = {orbit[row["code"]] for row in rows}
    orbit_ids = np.array([orbit[c] for c in codes])
    sq_gain = (actual-coarse)**2-(actual-predictions)**2
    orbit_gains = {int(o): float(sq_gain[orbit_ids == o].mean()) for o in np.unique(orbit_ids)}
    novel = [r for r in grid if orbit[r["code"]] not in seen_orbits]
    locked = test["lock"]
    generic = locked["generic"]
    novel_summary = {"tables": len({r["code"] for r in novel}), "episodes": len(novel),
                     "methods": {m: paired_interval(mean_by_block(novel, lambda r: r["grammar"][m]))
                                 for m in grid[0]["grammar"]},
                     "versus_interaction": paired_interval(mean_by_block(novel,
                                                    lambda r: r["grammar"][generic] - r["interaction"]))}
    by_method = {m: {key: paired_interval(mean_by_block(rows, lambda r: r["accuracy"][m][column]))
                    for column, key in enumerate(("withheld", "observed"))} for m in rows[0]["accuracy"]}
    table_families = test["results"]["families"]
    return dict(primary=test["results"]["primary"], methods=by_method,
                crossed={key: difference(rows, "siglip", "hand_selector", column)
                         for column, key in enumerate(("withheld", "observed"))},
                contrasts={key: difference(rows, a, b, 0) for key, a, b in
                           (("matched_over_fixed", "matched", locked["numeric"]),
                            ("matched_over_hand", "matched", "hand_matched"),
                            ("matched_over_generic", "matched", generic),
                            ("adaptive_over_fixed", "siglip", locked["numeric"]))},
                families=table_families, novel_tables=novel_summary, mechanism=mechanism["summary"],
                transport=dict(table_codes=codes, cube=predictions.tolist(), degree_only=coarse.tolist(),
                               visual=actual.tolist(), degree=degree.tolist(),
                               pearson=float(np.corrcoef(predictions, actual)[0, 1]),
                               spearman=float(spearmanr(predictions, actual).statistic),
                               mae_cube=float(np.mean(abs(predictions-actual))),
                               mae_degree=float(np.mean(abs(coarse-actual))),
                               mse_cube=float(np.mean((predictions-actual)**2)),
                               mse_degree=float(np.mean((coarse-actual)**2)),
                               equal_orbit_gain=float(np.mean(list(orbit_gains.values()))),
                               novel_orbit_table_gain=float(sq_gain[~np.isin(orbit_ids, list(seen_orbits))].mean()),
                               orbit_gains=orbit_gains))


def transport_figure(summary, folder):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 3.1), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.02, 1.28]})
    plt.rcParams["pdf.fonttype"] = 42
    blue, dark, green = "#0072B2", "#2B3541", "#008467"
    names = ("observed", "withheld")
    methods = summary["methods"]
    for model, label, color, marker, offset in (("siglip", "SigLIP weights", blue, "o", -.10),
                                                ("hand_selector", "Handcrafted weights", dark, "s", .10)):
        stats = [methods[model][k] for k in names]
        values = 100 * np.array([s["mean"] for s in stats])
        errors = abs(100*np.array([s["nominal_interval"] for s in stats]).T-values)
        left.errorbar(np.arange(2)+offset, values, yerr=errors, color=color, marker=marker, markersize=4,
                      linewidth=1.35, capsize=3, label=label)
    left.set(xticks=[0, 1], xticklabels=["Observed", "Withheld"], ylabel="Balanced accuracy (%)",
             ylim=[34, 98], xlim=[-.45, 1.45], title="A  Same fits, different weights")
    left.legend(loc="upper right", frameon=False, fontsize=8)
    data = summary["transport"]
    for d, marker, color in zip((1, 2, 3), ("D", "s", "o"), (dark, green, blue)):
        mask = np.array(data["degree"]) == d
        right.scatter(100*np.array(data["cube"])[mask], 100*np.array(data["visual"])[mask],
                      s=14, marker=marker, color=color, alpha=.62, linewidths=0, label=f"Order {d}")
    limits = [-56, 61]
    right.plot(limits, limits, linestyle="--", linewidth=1, color="#86939C", zorder=0)
    right.axvline(0, color="#d7dce0", linewidth=1, zorder=0)
    right.axhline(0, color="#d7dce0", linewidth=1, zorder=0)
    right.set(xlim=limits, ylim=limits, xlabel="Exact-bit adaptive gain (pp)", ylabel="Food-101 adaptive gain (pp)",
              title="B  Predicting the effect of weighting")
    right.legend(loc="lower right", frameon=False, fontsize=8)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "selector_transport.pdf", metadata={"Title": "Frozen selection and cube prediction"})
    plt.close(fig)


def prior_figure(summary, generic, folder):
    fig, left = plt.subplots(figsize=(7.1, 3.0), layout="constrained")
    names = ("fixed_reader", "matched", "expanded", "broad", generic)
    labels = ("Fixed numerical reader", "Matched rule grammar", "Expanded rule grammar", "Uniform table grammar",
              "Generic program grammar")
    values = np.array([summary["methods"][k]["withheld"]["mean"] for k in names])*100
    errors = abs(100*np.array([summary["methods"][k]["withheld"]["nominal_interval"] for k in names]).T-values)
    y = np.arange(len(names))
    for index, value in enumerate(values):
        left.errorbar(value, y[index], xerr=errors[:, index:index+1], marker="o", markersize=5, capsize=3,
                      color="#5A6570" if index == 0 else "#0072B2", linewidth=1.4)
    exact = summary["mechanism"]["all"]["scores"]
    values = 100 * np.array([exact[f"perfect_{kind}"] for kind in ("matched", "broad", "generic")])
    left.scatter(values, [1, 3, 4], color="#D55E00", marker="D", s=32, label="Same grammar, exact bits")
    left.scatter([np.nan], [np.nan], color="#0072B2", marker="o", label="Visual grammar")
    left.axvline(50, linestyle="--", color="#a6b0b7", linewidth=1)
    left.set(yticks=y, yticklabels=labels, xlim=[32, 99], xlabel="Accuracy on withheld combinations (%)")
    left.invert_yaxis()
    left.spines[["top", "right", "left"]].set_visible(False)
    left.tick_params(axis="y", length=0)
    left.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(folder / "grammar_priors.pdf", metadata={"Title": "Visual grammar priors and perfect-bit controls"})
    plt.close(fig)


def main():
    plt.switch_backend("Agg")
    test = json.loads((ROOT / "food_test.json").read_bytes())
    cube = json.loads((ROOT / "cube.json").read_bytes())
    mechanism = json.loads((ROOT / "food_mechanism.json").read_bytes())
    summary = make_summary(test, cube, mechanism)
    write_json(ROOT / "paper_results.json", summary)
    PAPER.mkdir(exist_ok=True)
    transport_figure(summary, PAPER)
    prior_figure(summary, test["lock"]["generic"], PAPER)
    for part in ("crossed", "contrasts"):
        print(part, {name: (v["mean"], v["nominal_interval"]) for name, v in summary[part].items()})
    print(summary["novel_tables"]["tables"], summary["novel_tables"]["versus_interaction"]["mean"])


if __name__ == "__main__":
    main()
