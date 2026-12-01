import json
import time
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.temporal_orbits.algebra import compose, signature
from research.temporal_orbits.circuit_data import RACING, TEST_DRIVERS
from research.temporal_orbits.data import ROOT
from research.temporal_orbits.readout import unit


def tokens(row, substrate, atom=False):
    key = row["key"] + ("_atom" if atom else "")
    with np.load(RACING / (key + "_tokens.npz"), allow_pickle=False) as data:
        return data[substrate]


def template(path):
    axis = np.linspace(0, 1, len(path))
    target = np.linspace(0, 1, 48)
    return unit(np.column_stack([np.interp(target, axis, col) for col in path.T]).flatten())


def edges(path):
    return unit(np.concatenate((path[:8].mean(axis=0), path[-8:].mean(axis=0))))


def fraction(scores, answer, allowed=None):
    truth = scores[np.arange(len(scores)), answer]
    keep = np.ones_like(scores, dtype=bool) if allowed is None else allowed
    higher = ((scores > truth[:, None] + 1e-9) & keep).any(axis=1)
    ties = ((abs(scores - truth[:, None]) <= 1e-9) & keep).sum(axis=1)
    return (~higher) / np.maximum(ties, 1)


def natural(clips):
    results = {}
    for track in ("vegas", "miami"):
        group = [c for c in clips if c["track"] == track]
        supports = sorted([c for c in group if c["training"]], key=lambda c: c["sector"])
        test = [c for c in group if not c["training"]]
        answer = np.array([c["sector"] for c in test])
        assert len({c["driver"] for c in supports}) == 3 and not {c["driver"] for c in supports} & {c["driver"] for c in test}
        for source in ("clip", "raw"):
            paths = [tokens(c, source) for c in supports]
            atoms = [signature(p) for p in paths]
            words = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
            programs = [compose(atoms, w) for w in words]
            series = [np.concatenate([paths[j] for j in w]) for w in words]
            query = [tokens(c, source) for c in test]
            signatures = [signature(p) for p in query]
            scores = {f"level_{d}": np.stack([s.coordinates(d) for s in signatures]) @
                                     np.stack([p.coordinates(d) for p in programs]).T for d in (1, 2, 3)}
            scores["first_last"] = np.stack([edges(p) for p in query]) @ np.stack([edges(p) for p in series]).T
            scores["ordered_template"] = np.stack([template(p) for p in query]) @ np.stack([template(p) for p in series]).T
            direct = signature(series[0])
            errors = [np.max(abs(direct.coordinates(d) - programs[0].coordinates(d))) for d in (1, 2, 3)]
            result = {}
            for name, value in scores.items():
                acc = fraction(value, answer)
                result[name] = dict(accuracy=float(acc.mean()), by_driver={
                    str(driver): float(acc[[c["driver"] == driver for c in test]].mean()) for driver in TEST_DRIVERS},
                    scores=value.tolist())
            results[track + "_" + source] = dict(test=[c["key"] for c in test], answer=answer.tolist(),
                                                 composition_error=max(errors), methods=result)
    return results


def word_bank(paths, words):
    atoms = [signature(p) for p in paths]
    start = time.perf_counter()
    programs = [compose(atoms, w) for w in words]
    build = time.perf_counter() - start
    banks = {f"level_{d}": np.stack([p.coordinates(d) for p in programs]) for d in (1, 2, 3)}
    banks["ordered_template"] = np.stack([template(np.concatenate([paths[j] for j in w])) for w in words])
    return banks, build


def catalog(clips):
    train = sorted([c for c in clips if c["training"]], key=lambda c: (c["track"], c["sector"]))
    words = list(product(range(6), repeat=4))
    answers = np.arange(len(words))
    inventory = np.sort(words, axis=1)
    matched = (inventory[:, None] == inventory[None]).all(axis=-1)
    rank_order = np.random.default_rng(20261201).permutation(len(words))
    enroll, build = word_bank([tokens(c, "clip") for c in train], words)
    collision = [(words.index((a, b, b, a)), words.index((b, a, a, b))) for a in range(6) for b in range(a + 1, 6)]
    sample = np.stack([np.max(abs(enroll[f"level_{d}"][i] - enroll[f"level_{d}"][j]))
                       for d in (1, 2, 3) for i, j in collision]).reshape(3, -1)
    report = dict(classes=len(words), build_seconds=build, max_abba_baab_coordinate_gaps=sample.max(axis=1).tolist(),
                  min_abba_baab_coordinate_gaps=sample.min(axis=1).tolist(),
                  catalog_bytes={k: v.nbytes for k, v in enroll.items()}, drivers={})
    for driver in TEST_DRIVERS:
        choices = [c for c in clips if not c["training"] and c["driver"] == driver]
        atoms = [min((c for c in choices if c["track"] == s["track"] and c["sector"] == s["sector"]),
                     key=lambda c: c["lap"]) for s in train]
        paths = [tokens(c, "clip", atom=True) for c in atoms]
        observations = [np.concatenate([paths[symbol] for symbol in word]) for word in words]
        observed = [signature(stream) for stream in observations]
        query = {f"level_{d}": np.stack([s.coordinates(d) for s in observed]) for d in (1, 2, 3)}
        query["ordered_template"] = np.stack([template(stream) for stream in observations])
        result = {}
        for name, bank in enroll.items():
            scores = query[name] @ bank.T
            paired = []
            for i, j in collision:
                paired.extend(fraction(scores[np.ix_([i, j], [i, j])], np.array([0, 1])).tolist())
            stability = {}
            old = rank_order[:32]
            old_score = scores[np.ix_(old, old)]
            assert np.allclose(old_score, query[name][old] @ bank[old].T, atol=1e-12)
            for size in (32, 256, len(words)):
                indices = rank_order[:size]
                stability[str(size)] = float(fraction(scores[np.ix_(old, indices)], np.arange(len(old))).mean())
            result[name] = dict(all=float(fraction(scores, answers).mean()),
                                same_inventory=float(fraction(scores, answers, matched).mean()),
                                collision=float(np.mean(paired)), first_32_as_catalog_grows=stability)
        report["drivers"][str(driver)] = dict(atoms=[c["key"] for c in atoms], methods=result)
    return report


def main():
    clips = json.loads((ROOT / "circuit_manifest.json").read_bytes())["clips"]
    results = natural(clips)
    (ROOT / "circuit_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print({k: {m: v["accuracy"] for m, v in r["methods"].items()} for k, r in results.items()}, flush=True)
    results = catalog(clips)
    (ROOT / "catalog_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(results["drivers"]["4"]["methods"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
