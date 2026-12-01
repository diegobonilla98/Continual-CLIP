import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, encode_texts, load_model_and_processor
from research.partition_rules.assignment import EQUALITY, PERM
from research.partition_rules.boards import ROOT, digest, save_json
from research.partition_rules.natural_evaluate import bootstrap_weights
from research.partition_rules.natural_photos import COLORS, PHRASES


def random_anchors(text, rng):
    axis = text.mean(axis=0)
    axis /= np.linalg.norm(axis)
    parallel = (text @ axis)[:, None] * axis
    u, scale, _ = np.linalg.svd(text - parallel, full_matrices=False)
    rank = (scale > 1.e-6).sum()
    trial = rng.normal(size=(len(axis), rank))
    basis = np.linalg.qr(trial - axis[:, None] * (axis @ trial))[0]
    rotated = parallel + (u[:, :rank] * scale[:rank]) @ basis.T
    if not np.allclose(rotated @ rotated.T, text @ text.T, atol=1.e-6):
        raise ValueError("Null lost phrase geometry")
    return rotated


def score(affinity, draws, truth, test, groups):
    perceived = affinity[test].argmax(axis=1)
    rank = affinity[draws][:, np.arange(4)[None, :], PERM].sum(axis=-1)
    tie = (rank == rank.max(axis=1, keepdims=True)).astype(float)
    tie /= tie.sum(axis=1, keepdims=True)
    label = EQUALITY[truth[draws]]
    codes = np.einsum("dq,dqk->dk", tie, label[:, np.argsort(PERM, axis=1)])
    prediction = codes[:, perceived]
    positive = EQUALITY[truth[test]].astype(bool)
    correct = (1 + np.sign(prediction - .5) * (2 * positive.astype(int) - 1)) / 2
    mass = []
    for g in np.unique(groups):
        pos = (groups == g) & positive
        neg = (groups == g) & ~positive
        if pos.any() and neg.any():
            p = np.bincount(perceived[pos], minlength=4) / pos.sum()
            n = np.bincount(perceived[neg], minlength=4) / neg.sum()
            mass.append(p[:, None] * n)
    wins = (1 + np.sign(codes[:, :, None] - codes[:, None, :])) / 2
    auc = np.einsum("dij,gij->dg", wins, np.array(mass))
    cells = np.stack([correct[:, truth[test] == s].mean(axis=1) for s in range(4)])
    return prediction, correct.mean(axis=0), cells.mean(axis=0), auc.mean(axis=0)


def main():
    torch.set_num_threads(2)
    manifest = json.loads((ROOT / "assignment_manifest.json").read_text())
    draws = np.array(manifest["draws"]["balanced"])
    rows = manifest["photos"]
    truth = np.array([r["state"] for r in rows])
    species = np.array([r["species"] for r in rows])
    test = np.where([not r["support"] for r in rows])[0]
    rare = np.unique(draws[truth[draws] == 2])
    groups = species[test]
    weights, _ = bootstrap_weights(groups, truth[test])
    result = {"source": digest(ROOT / "specificity.py"), "protocol": digest(ROOT / "specificity.md"), "models": {}}
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        model, proc, _ = load_model_and_processor(name, device="cpu", local_files_only=True)
        prompts = list(PHRASES)
        for a, b in (("wings", "tail"), ("beak", "legs")):
            prompts.extend(f"a photo of a bird with {x} {a} and {y} {b}" for x, y in product(COLORS, repeat=2))
        directions = encode_texts(model, proc, prompts).numpy().astype(float)
        with np.load(ROOT / f"assignment_{tag}.npz", allow_pickle=False) as data:
            vectors = data["pooled"].astype(float)
            original = data["phrase"]
        if not np.allclose(vectors @ directions[:4].T, original, atol=4.e-5):
            raise ValueError("Independent text encoding differs from recorded phrase readout")
        base = score(original, draws, truth, test, groups)
        recoded = score(original[:, [2, 0, 3, 1]], draws, truth, test, groups)
        if not np.array_equal(base[0], recoded[0]):
            raise ValueError("Consistent code permutation changed learned membership")
        bins = np.random.default_rng(2160).integers(len(base[3]), size=(10000, len(base[3])))
        measures = {}
        for key, affinity in (("crown_breast", original), ("wings_tail", vectors @ directions[4:8].T),
                              ("beak_legs", vectors @ directions[8:].T)):
            _, correct, macro, auc = score(affinity, draws, truth, test, groups)
            measures[key] = {"cell_macro": macro.mean(), "within_species_auc": auc.mean(),
                             "within_species_interval": np.quantile(auc[bins].mean(axis=1), [.025, .975]).tolist(),
                             "intended_minus_this_cell_macro_ci": np.quantile(weights @ (base[1] - correct), [.025, .975]).tolist(),
                             "intended_minus_this_within_species_ci": np.quantile((base[3] - auc)[bins].mean(axis=1), [.025, .975]).tolist()}
        rng = np.random.default_rng(59181)
        nulls = []
        for _ in range(64):
            affinity = vectors @ random_anchors(directions[:4], rng).T
            _, _, macro, auc = score(affinity, draws, truth, test, groups)
            nulls.append([macro.mean(), auc.mean()])
        result["models"][tag] = {"methods": measures, "within_species_groups": len(base[3]),
                                "rotations_median_p95": np.quantile(nulls, [.5, .95], axis=0).tolist(),
                                "leave_one_rare_support_out": {str(rows[i]["id"]): base[2][~(draws == i).any(axis=1)].mean() for i in rare},
                                "reindexed_identical_decisions": int(base[0].size)}
        print(tag, measures, flush=True)
    save_json(ROOT / "specificity_results.json", result)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
