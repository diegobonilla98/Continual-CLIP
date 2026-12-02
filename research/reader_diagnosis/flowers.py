import json
import os
from hashlib import file_digest
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.banks import NAMES, bank, fitted
from research.confirmation.tasks import CELLS


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "confirmation"
CACHE = Path(os.environ.get("CONFIRMATION_DATA", "D:/hf/confirmatory_concepts"))
SEED = 35518
TIE_TOLERANCE = 1e-10


def withheld_accuracy(scores, row, tolerance):
    cells = row["omitted"]
    labels = 2 * np.asarray(row["rule"], dtype=int)[cells] - 1
    margins = np.asarray(scores).reshape(*scores.shape[:-1], -1, 8)[..., cells] * labels
    return ((margins > tolerance) + 0.5 * (np.abs(margins) <= tolerance)).mean(axis=(-2, -1))


def diagnose(row, vectors, categories):
    indices = np.asarray(row["support"] + row["query"])
    labels = np.asarray(row["signs"])
    bits = (categories[indices] == row["group"][1]).astype(int)
    assert np.array_equal(bits[:len(labels)], CELLS[row["cells"]])
    output = {}
    seen = np.unique(row["cells"])
    positive = np.asarray(row["rule"], dtype=bool)[seen]
    for selector in ("siglip", "hand"):
        cell_accuracy = np.asarray(row["scores"][selector]["cells"])[seen]
        output[selector + "_seen"] = float((cell_accuracy[positive].mean() + cell_accuracy[~positive].mean()) / 2)
        output[selector + "_withheld"] = row["scores"][selector]["withheld"]
    for mode, stack in (("visual", vectors[indices]), ("bits", np.eye(2)[bits])):
        weights, predictions = fitted(bank(stack)[0], labels)
        archived = row["weights"]["siglip" if mode == "visual" else "category_oracle"]
        np.testing.assert_allclose(weights, archived, atol=2e-6)
        if mode == "visual":
            replay = withheld_accuracy(weights @ predictions, row, 0)
            np.testing.assert_allclose(replay, row["scores"]["siglip"]["withheld"])
        reader_scores = withheld_accuracy(predictions, row, TIE_TOLERANCE)
        output[mode] = dict(weighted=float(withheld_accuracy(weights @ predictions, row, TIE_TOLERANCE)),
                            best_single=float(reader_scores.max()), individual=reader_scores.tolist())
    return dict(block=row["block"], repeat=row["repeat"], family=row["family"], **output)


def summarize(rows):
    blocks = sorted({row["block"] for row in rows})
    values = []
    for block in blocks:
        paired = []
        for row in rows:
            if row["block"] == block:
                visual, bits = row["visual"], row["bits"]
                seen_gain = row["siglip_seen"] - row["hand_seen"]
                withheld_gain = row["siglip_withheld"] - row["hand_withheld"]
                paired.append([visual["weighted"], visual["best_single"], bits["weighted"],
                               bits["best_single"], visual["best_single"] - visual["weighted"],
                               bits["weighted"] - visual["weighted"], row["family_transfer"],
                               row["global_transfer"], seen_gain, withheld_gain, seen_gain - withheld_gain])
        values.append(np.mean(paired, axis=0))
    values = np.asarray(values)
    draws = np.random.default_rng(SEED).integers(len(blocks), size=(10000, len(blocks)))
    lower, upper = np.quantile(values[draws].mean(axis=1), [.025, .975], axis=0)
    keys = ("visual_weighted", "visual_best_single", "bits_weighted", "bits_best_single",
            "visual_best_minus_weighted", "bits_minus_visual_weighted", "family_transfer", "global_transfer",
            "crossed_seen", "crossed_withheld", "crossed_seen_minus_withheld")
    return {key: dict(mean=float(mean), interval=[float(lo), float(hi)])
            for key, mean, lo, hi in zip(keys, values.mean(axis=0), lower, upper)}


def main():
    manifest = json.loads((ARCHIVE / "flower_manifest.json").read_bytes())
    path = CACHE / "flowers_features.npz"
    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == manifest["descriptors"]
    with np.load(path) as arrays:
        vectors, categories = arrays["siglip"], arrays["categories"]
    rows = json.loads((ARCHIVE / "flower_test.json").read_bytes())
    selected = [r for r in rows if r["family"] != "single" and r["shots"] == 4]
    trials = [diagnose(row, vectors, categories) for row in selected]
    assert len(trials) == 1008 and len({r["block"] for r in trials}) == 36
    families = sorted({r["family"] for r in trials})
    for block in sorted({r["block"] for r in trials}):
        donors = [r for r in trials if r["block"] != block]
        global_reader = np.argmax(np.mean([r["visual"]["individual"] for r in donors], axis=0))
        for family in families:
            family_reader = np.argmax(np.mean([r["visual"]["individual"] for r in donors
                                               if r["family"] == family], axis=0))
            for row in trials:
                if row["block"] == block and row["family"] == family:
                    row["global_transfer"] = row["visual"]["individual"][global_reader]
                    row["family_transfer"] = row["visual"]["individual"][family_reader]
    summary = {"relational": summarize(trials)}
    for family in families:
        summary[family] = summarize([r for r in trials if r["family"] == family])
    result = dict(representation_sha256=manifest["descriptors"], readers=NAMES,
                  tie_tolerance=TIE_TOLERANCE, summary=summary, trials=trials)
    (ROOT / "flowers.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
                                       encoding="utf-8", newline="\n")
    for family, outcomes in summary.items():
        print(family, {key: round(100 * value["mean"], 2) for key, value in outcomes.items()})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
