import json
from hashlib import file_digest

import numpy as np
from threadpoolctl import threadpool_limits

from research.final_study.experiment import DRAW_COUNTS, TABLES, evaluate, make_kernels, pools
from research.reader_diagnosis.teaching import ROOT
from research.review_followup import audit


BASELINES = ("hand", "uniform", "combined", "shuffle_within")


def folds(support, signs):
    sharing = (support[:, None, :, None] == support[None, :, None, :]).any(axis=(2, 3))
    available = ~sharing
    has_positive = (available & (signs == 1)).any(axis=1)
    has_negative = (available & (signs == -1)).any(axis=1)
    return dict(total=len(signs), empty=int((available.sum(axis=1)==0).sum()),
                two_signs=int((has_positive & has_negative).sum()))


def run(dataset, shots):
    receipt = json.loads((audit.FINAL / "encoding.json").read_bytes())["datasets"][dataset]
    path = audit.CACHE / f"{dataset}.npz"
    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == receipt["file_sha256"]
    with np.load(path) as arrays:
        labels = arrays["labels"]
        vectors = {key: arrays[key] for key in audit.ENCODERS[:-1]}
    keep = audit.allowed_rows(dataset, labels, receipt)
    saved = json.loads((audit.FINAL / f"{dataset}_trials.json").read_bytes())
    archived = {(r["block"], r["repeat"], r["family"]): r for r in saved["records"] if r["shots"] == shots}
    output = {}
    for assignment in saved["assignments"]:
        block, repeat = assignment["block"], assignment["repeat"]
        query = np.asarray(assignment["query"])
        group = assignment["group"][::(-1 if repeat % 2 else 1)]
        classes = pools(dataset, labels, group, keep)
        vectors["oracle"] = np.eye(2)[(labels[:, 0] == group[1]).astype(int)]
        existing = np.asarray(assignment["teaching"])
        for family_index, (family, table) in enumerate(TABLES.items()):
            support = np.asarray(assignment["tasks"][family][str(shots)])
            for mode in audit.MODES:
                cells = support // 16
                pairs = existing[support]
                if mode.startswith("unique"):
                    rng = np.random.default_rng(864221 + block * 100 + repeat * 10 + family_index)
                    if mode == "unique_random":
                        cells = np.concatenate([rng.choice(np.flatnonzero(table == sign), shots) for sign in (0, 1)])
                    pairs = audit.unique_pairs(rng, classes, cells)
                assert not np.intersect1d(pairs, query).size
                signs = 2*table[cells]-1
                joined = np.concatenate((pairs, query))
                outputs = audit.model_outputs(vectors, joined, signs, mode)
                if mode == "original":
                    previous = archived[(block, repeat, family)]
                    for name in audit.SCORERS:
                        np.testing.assert_allclose(evaluate(outputs[0][name] @ outputs[1][name], table),
                                                   previous["results"][name]["weighted"])
                if mode.startswith("unique"):
                    for name in audit.SCORERS:
                        kernel, _ = make_kernels(vectors[name], joined)
                        np.testing.assert_allclose(audit.grouped_weights(kernel, pairs, signs),
                                                   outputs[0][name], atol=1e-10, rtol=1e-8)
                output[(mode, block, repeat, family)] = outputs, cells, pairs
    return output


def main():
    archived = json.loads((audit.ROOT / "diagnostics.json").read_bytes())
    report = {}
    for shots in DRAW_COUNTS:
        by_dataset = {}
        for dataset in audit.COHORTS:
            data = run(dataset, shots)
            rows = audit.comparison_rows(data)
            summary = {}
            for mode in audit.MODES:
                used = [row for row in rows if row["mode"] == mode]
                all_folds = [folds(support, 2*TABLES[family][cells]-1)
                             for (method, _, _, family), (_, cells, support) in data.items() if method == mode]
                summary[mode] = dict(folds={k: sum(stage[k] for stage in all_folds) for k in all_folds[0]},
                                     episodes=len(used), repeated_sources=sum(row["duplicate"] for row in used),
                                     missing_sign_cells={str(sign): sum(int(TABLES[row["family"]][int(c)] == sign)
                                                        for row in used for c in row["readers"]["siglip"]["missing_cells"])
                                                         for sign in (0, 1)},
                                     effects={name: {baseline: audit.summarize(rows, mode, name, baseline)
                                                     for baseline in BASELINES} for name in audit.SCORERS})
                if shots == 4:
                    old = archived[dataset]["summary"][mode]
                    for name in audit.SCORERS:
                        for baseline in BASELINES:
                            assert old[name][baseline] == summary[mode]["effects"][name][baseline]
            by_dataset[dataset] = summary
            print(dataset, shots, {mode: np.round(100 * detail["effects"]["siglip"]["hand"]["mean"], 2)
                                   for mode, detail in summary.items()}, flush=True)
        report[shots] = by_dataset
    (ROOT / "source_audit_curves.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n",
                                                  encoding="utf-8", newline="\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
