import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from research.final_study.experiment import (
    CELLS, RIDGE, TABLES, candidates, evaluate, make_kernels, pools, softmax,
)
from research.final_study.features import CACHE, ROOT as FINAL


ROOT = Path(__file__).resolve().parent
ENCODERS = ("clip", "siglip", "hand", "oracle")
SCORERS = ENCODERS[:2]
COHORTS = ("cifar100", "dtd")
MODES = ("original", "grouped", "unique_matched", "unique_random")
SHOTS = 4


def allowed_rows(dataset, labels, receipt):
    keep = np.ones(len(labels), dtype=bool)
    duplicate_groups = receipt.get("exact_pixel_duplicates")
    if duplicate_groups is None:
        by_hash = {}
        for i, (_, digest) in enumerate(receipt["dtd_identifiers"]):
            by_hash.setdefault(digest, []).append(i)
        duplicate_groups = [group for group in by_hash.values() if len(group) > 1]
    class_leaves = {parent: np.unique(labels[labels[:, 0] == parent, 1])[:2]
                    for parent in set(labels[:, 0])}
    for group in duplicate_groups:
        def is_support(i):
            parent, child = labels[i]
            return child in class_leaves[parent] if dataset == "cifar100" else child == 0
        keep[sorted(group, key=lambda i: (is_support(i), i))[1:]] = False
    return keep


def unique_pairs(rng, classes, cells):
    draws = [iter(rng.permutation(pool[0])) for pool in classes]
    support = np.array([[next(draws[role]) for role in CELLS[cell]] for cell in cells])
    assert len(np.unique(support)) == support.size
    return support


def grouped_weights(bank, support, signs):
    shared = (support[:, None, :, None] == support[None, :, None, :]).any(axis=(2, 3))
    scores = np.zeros(len(bank))
    for held_out, overlap in enumerate(shared):
        fit = np.flatnonzero(~overlap)
        cov = bank[:, fit[:, None], fit] + RIDGE * np.eye(len(fit))
        coefficients = np.linalg.solve(cov, np.broadcast_to(signs[fit], (len(bank), len(fit)))[..., None])
        predictions = (bank[:, held_out, fit, None] * coefficients).sum(axis=(1, 2))
        scores -= np.logaddexp(0., -4 * signs[held_out] * predictions)
    return softmax(scores)


def model_outputs(vectors, pairs, signs, mode):
    train = np.arange(len(signs))
    weights, predictions, combined = {}, {}, {}
    for source in ENCODERS:
        k, _ = make_kernels(vectors[source], pairs)
        preds, weights[source] = candidates(k, signs, train)
        if mode == "grouped":
            weights[source] = grouped_weights(k, pairs[train], signs)
        if source in SCORERS:
            predictions[source] = preds[:, len(train):]
            kernel = k.mean(axis=0)
            model = np.linalg.solve(kernel[np.ix_(train, train)] + RIDGE*np.eye(len(train)), signs)
            combined[source] = kernel[len(train):, train] @ model
    return weights, predictions, combined


def run(dataset):
    receipt = json.loads((FINAL / "encoding.json").read_bytes())["datasets"][dataset]
    path = CACHE / f"{dataset}.npz"
    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == receipt["file_sha256"]
    with np.load(path) as arrays:
        labels = arrays["labels"]
        vectors = {key: arrays[key] for key in ENCODERS[:-1]}
    keep = allowed_rows(dataset, labels, receipt)
    saved = json.loads((FINAL / f"{dataset}_trials.json").read_bytes())
    grouped = {}
    archived = {(r["block"], r["repeat"], r["family"]): r for r in saved["records"] if r["shots"] == SHOTS}
    for assignment in saved["assignments"]:
        block, repeat = assignment["block"], assignment["repeat"]
        query = np.asarray(assignment["query"])
        group = assignment["group"][::(-1 if repeat % 2 else 1)]
        classes = pools(dataset, labels, group, keep)
        vectors["oracle"] = np.eye(2)[(labels[:, 0] == group[1]).astype(int)]
        existing = np.asarray(assignment["teaching"])
        for family, table in TABLES.items():
            support = np.asarray(assignment["tasks"][family][str(SHOTS)])
            for mode in MODES:
                cells = support // 16
                pairs = existing[support]
                if mode.startswith("unique"):
                    rng = np.random.default_rng(864221 + block * 100 + repeat * 10 + list(TABLES).index(family))
                    if mode == "unique_random":
                        cells = np.concatenate([rng.choice(np.flatnonzero(table == sign), SHOTS) for sign in (0, 1)])
                    pairs = unique_pairs(rng, classes, cells)
                assert not np.intersect1d(pairs, query).size
                signs = 2*table[cells]-1
                outputs = model_outputs(vectors, np.concatenate((pairs, query)), signs, mode)
                if mode == "original":
                    previous = archived[(block, repeat, family)]
                    for name in SCORERS:
                        assert np.isclose(evaluate(outputs[0][name] @ outputs[1][name], table),
                                          previous["results"][name]["weighted"])
                if mode.startswith("unique"):
                    for name in SCORERS:
                        k, _ = make_kernels(vectors[name], pairs)
                        assert np.allclose(grouped_weights(k, pairs, signs), outputs[0][name], atol=1e-8)
                grouped[(mode, block, repeat, family)] = (outputs, cells, pairs)
    return grouped


def comparison_rows(data):
    blocks = sorted({key[1] for key in data})
    weights_by_mode = {}
    for mode in MODES:
        weights_by_mode[mode] = np.mean([[outputs[0][source] for source in ENCODERS]
                                  for (m, _, _, _), (outputs, _, _) in data.items() if m == mode], axis=0)
    rows = []
    for (mode, block, repeat, family), (outputs, cells, support) in data.items():
        donors = [other for other in blocks if other != block]
        weights, prediction, combined = outputs
        within = [[data[(mode, other, repeat, family)][0][0][source] for other in donors]
                  for source in SCORERS]
        across = [[data[(mode, other, repeat, task)][0][0][source]
                   for other in donors for task in TABLES if task != family] for source in SCORERS]
        block_prior = np.mean([[data[(mode, block, trial, task)][0][0][source] for source in SCORERS]
                               for trial in range(4) for task in TABLES], axis=0)
        fixed = (len(blocks) * weights_by_mode[mode][:len(SCORERS)] - block_prior) / (len(blocks)-1)
        table = TABLES[family]
        record = dict(mode=mode, block=block, repeat=repeat, family=family,
                      support=support.tolist(), cells=cells.tolist(), duplicate=len(np.unique(support)) != support.size,
                      weights={key: value.tolist() for key,value in weights.items()}, readers={})
        for i, name in enumerate(SCORERS):
            pred = prediction[name]
            scores = {source: weights[source] @ pred for source in ENCODERS}
            scores.update(joint=pred[0], uniform=pred.mean(axis=0), combined=combined[name],
                          fixed=fixed[i] @ pred, family_prior=np.mean(within[i], axis=0) @ pred)
            value = {key: float(evaluate(score, table)) for key,score in scores.items()}
            value["shuffle_within"] = float(np.mean([evaluate(w @ pred, table) for w in within[i]]))
            value["shuffle_across"] = float(np.mean([evaluate(w @ pred, table) for w in across[i]]))
            missing = np.flatnonzero(~np.isin(np.arange(4), cells))
            missing_accuracy = ((1 + np.sign(scores[name].reshape(4, -1))*(2*table-1)[:, None])/2).mean(axis=1)
            value["missing_cells"] = {str(c): float(missing_accuracy[c]) for c in missing}
            record["readers"][name] = value
        rows.append(record)
    return rows


def summarize(rows, mode, name, baseline):
    selected = [r for r in rows if r["mode"] == mode]
    blocks = sorted({r["block"] for r in selected})
    def mean_delta(records):
        return np.mean([r["readers"][name][name] - r["readers"][name][baseline] for r in records])
    per_block = np.array([mean_delta([r for r in selected if r["block"] == block]) for block in blocks])
    sample = np.random.default_rng(20261201).integers(len(blocks), size=(10000, len(blocks)))
    leave_out = (per_block.sum()-per_block)/(len(blocks)-1)
    return dict(mean=float(per_block.mean()), interval=np.quantile(per_block[sample].mean(axis=1), [.025, .975]).tolist(),
                positive_blocks=int((per_block > 0).sum()), blocks=per_block.tolist(), leave_one_out=[float(leave_out.min()), float(leave_out.max())],
                per_family={family: float(mean_delta([r for r in selected if r["family"] == family]))
                            for family in TABLES})


def main():
    report = {}
    for dataset in COHORTS:
        rows = comparison_rows(run(dataset))
        report[dataset] = dict(trials=rows, summary={mode: {name: {
            baseline: summarize(rows, mode, name, baseline)
            for baseline in ("joint", "hand", "oracle", "uniform", "combined", "fixed", "family_prior", "shuffle_within", "shuffle_across")}
            for name in SCORERS} for mode in MODES})
        for mode, detail in report[dataset]["summary"].items():
            print(dataset, mode, {name: {key: round(100*v["mean"], 2) for key,v in reader.items()}
                                  for name,reader in detail.items()})
    (ROOT / "diagnostics.json").write_text(json.dumps(report, separators=(",", ":"))+"\n",
                                           encoding="utf-8", newline="\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
