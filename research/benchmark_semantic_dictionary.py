import hashlib
import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import encode_texts, load_model_and_processor
from research.benchmark_cub import cluster_interval, near_neighbors
from retrieval import unit


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "audit"
OUTPUT = ROOT / "research" / "semantic_dictionary.json"
DEVELOPMENT = slice(0, 12)
TEST = slice(12, 48)
SHOTS = (1, 2, 5, 10, 16)
STEPS = (2, 4, 8, 16)
DRAW_SEEDS = (118, 127, 144, 151, 208, 310)
ROTATIONS = 16
STRENGTHS = (0., .125, .25, .5, 1.)
RESIDUAL_FRACTIONS = (.25, .5, 1.)
MIN_DEVELOPMENT_LABELS = 4
EDIT_METHODS = ("centroid", "semantic", "centroid_whole_phrase", "centroid_grounded")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def average_precision(scores, relevance):
    order = np.argsort(-scores, axis=-1, kind="stable")
    ranked = np.take_along_axis(scores, order, axis=-1)
    hits = np.take_along_axis(relevance, order, axis=-1)
    total = hits.sum(axis=-1)
    if np.any(total == 0):
        raise ValueError("Average precision requires at least one relevant item")
    count = scores.shape[-1]
    positions = np.arange(count)
    tie_ends = np.concatenate((ranked[..., :-1] != ranked[..., 1:], np.ones_like(ranked[..., :1], dtype=bool)), axis=-1)
    end = np.minimum.accumulate(np.where(tie_ends, positions, count)[..., ::-1], axis=-1)[..., ::-1]
    precision = hits.cumsum(axis=-1) / (positions + 1)
    return (hits * np.take_along_axis(precision, end, axis=-1)).sum(axis=-1) / total


def fit_code(target, atoms):
    residual = target.copy()
    coefficients = np.zeros((*target.shape[:-1], len(atoms)), dtype=target.dtype)
    path = {}
    for step in range(1, max(STEPS) + 1):
        affinity = residual @ atoms.T
        winner = affinity.argmax(axis=-1, keepdims=True)
        gain = np.take_along_axis(affinity, winner, axis=-1).clip(min=0.)
        current = np.take_along_axis(coefficients, winner, axis=-1)
        np.put_along_axis(coefficients, winner, current + gain, axis=-1)
        residual -= gain * atoms[winner[..., 0]]
        if step in STEPS:
            path[step] = coefficients.copy(), target - residual
    return path


def support_draws(train, shots):
    draws = []
    for seed in DRAW_SEEDS:
        rng = np.random.default_rng(seed)
        ids = np.stack([rng.permutation(train.shape[1])[:shots] for _ in train])
        draws.append(unit(train[np.arange(len(train))[:, None], ids].mean(axis=1)))
    return np.stack(draws)


def grounded_atoms(images, annotations, atoms):
    present = (annotations == 1).transpose(0, 2, 1)
    absent = (annotations == 0).transpose(0, 2, 1)
    present_n = present.sum(axis=-1, keepdims=True)
    absent_n = absent.sum(axis=-1, keepdims=True)
    eligible = (present_n >= 2) & (absent_n >= 2)
    contrast = (present @ images) / np.maximum(present_n, 1) - (absent @ images) / np.maximum(absent_n, 1)
    pooled = (contrast * eligible).sum(axis=0)
    direction = np.zeros_like(pooled)
    usable = np.linalg.norm(pooled, axis=-1) > 1.e-9
    direction[usable] = unit(pooled[usable])
    return unit(atoms + direction).astype(atoms.dtype), eligible.sum(axis=0).ravel()


def dictionaries(atoms, centered_examples, grounded):
    _, _, pcs = np.linalg.svd(centered_examples, full_matrices=False)
    signed = np.stack((pcs[: (len(atoms) + 1) // 2], -pcs[: (len(atoms) + 1) // 2]), axis=1).reshape(-1, atoms.shape[1])
    banks = {"semantic": atoms, "pca": signed[:len(atoms)].copy(), "grounded": grounded}
    rng = np.random.default_rng(5337)
    original_gram = atoms @ atoms.T
    for i in range(ROTATIONS):
        rotated = atoms[:, rng.permutation(atoms.shape[1])] * rng.choice([-1., 1.], atoms.shape[1]).astype(atoms.dtype)
        if not np.allclose(rotated @ rotated.T, original_gram, atol=2.e-6):
            raise ValueError("A dictionary control changed semantic Gram geometry")
        banks[f"rotated_{i:02d}"] = rotated
    return banks


def development_choices(images, atoms, annotations, blocked):
    classes = np.arange(12)
    supports = images[DEVELOPMENT, :16]
    gallery = images[DEVELOPMENT, 16:][~blocked[DEVELOPMENT]]
    labels = np.broadcast_to(classes[:, None], blocked[DEVELOPMENT].shape)[~blocked[DEVELOPMENT]]
    truth = np.broadcast_to(classes[None, :, None] == labels, (len(DRAW_SEEDS), len(classes), len(labels)))
    prototypes = {shots: support_draws(supports, shots) for shots in SHOTS}
    paths = defaultdict(lambda: defaultdict(list))
    for species in classes:
        outside = classes != species
        training = supports[outside].reshape(-1, images.shape[-1])
        background = unit(training.mean(axis=0))
        grounded, _ = grounded_atoms(supports[outside], annotations[DEVELOPMENT, :16][outside], atoms)
        banks = dictionaries(atoms, training - training.mean(axis=0), grounded)
        for shots, vectors in prototypes.items():
            dense = vectors[:, species:species + 1] - background
            for name, bank in banks.items():
                for steps, (_, reconstruction) in fit_code(dense, bank).items():
                    ap = average_precision(reconstruction @ gallery.T, truth[:, species:species + 1])
                    paths[(shots, name)][steps].extend(ap.ravel().tolist())
    scores = {key: {steps: float(np.mean(values)) for steps, values in grid.items()} for key, grid in paths.items()}
    return {key: max(grid, key=grid.get) for key, grid in scores.items()}, scores


def jaccard_codes(coefficients):
    mask = coefficients > 1.e-6
    values = []
    for a, b in combinations(mask, 2):
        union = (a | b).sum(axis=-1)
        values.append((a & b).sum(axis=-1) / np.maximum(union, 1))
    return np.mean(values, axis=0)


def test_identities(images, text, atoms, annotations, blocked, choices, development):
    examples = images[DEVELOPMENT, :16].reshape(-1, images.shape[-1])
    grounded, _ = grounded_atoms(images[DEVELOPMENT, :16], annotations[DEVELOPMENT, :16], atoms)
    banks = dictionaries(atoms, examples - examples.mean(axis=0), grounded)
    background = unit(examples.mean(axis=0))
    classes = np.arange(36)
    gallery = images[TEST, 16:][~blocked[TEST]]
    labels = np.broadcast_to(classes[:, None], blocked[TEST].shape)[~blocked[TEST]]
    truth = np.broadcast_to(classes[None, :, None] == labels, (len(DRAW_SEEDS), len(classes), len(labels)))
    report = {}
    for shots in SHOTS:
        raw = support_draws(images[TEST, :16], shots)
        dense = raw - background
        controls = {"class_name": text[TEST], "centroid": raw, "centered_centroid": dense}
        per_draw = {name: average_precision(np.broadcast_to(vector @ gallery.T, truth.shape), truth) for name, vector in controls.items()}
        all_paths = {name: fit_code(dense, bank) for name, bank in banks.items()}
        for name, path in all_paths.items():
            _, reconstruction = path[choices[shots, name]]
            per_draw[name] = average_precision(reconstruction @ gallery.T, truth)
        coefficients, reconstruction = all_paths["semantic"][choices[shots, "semantic"]]
        remainder = dense - reconstruction
        for fraction in RESIDUAL_FRACTIONS:
            per_draw[f"semantic_plus_{fraction:g}_residual"] = average_precision((reconstruction + fraction * remainder) @ gallery.T, truth)
        rotations = tuple(name for name in banks if name.startswith("rotated"))
        best_rotation = max(rotations, key=lambda name: development[shots, name][choices[shots, name]])
        per_draw["rotation_mean"] = np.stack([per_draw[name] for name in rotations]).mean(axis=0)
        steps = choices[shots, "semantic"]
        per_draw["rotation_mean_matched_steps"] = np.stack([
            average_precision(all_paths[name][steps][1] @ gallery.T, truth) for name in rotations]).mean(axis=0)
        per_species = {name: values.mean(axis=0) for name, values in per_draw.items()}
        report[shots] = {"chosen_steps": {name: choices[shots, name] for name in banks},
                         "development_grid": {name: development[shots, name] for name in banks},
                         "development_selected_rotation": best_rotation,
                         "macro_ap": {name: float(values.mean()) for name, values in per_species.items()},
                         "paired_semantic_minus": {name: cluster_interval(per_species["semantic"] - per_species[name])
                             for name in ("centroid", "centered_centroid", "pca", "grounded", "rotation_mean", "rotation_mean_matched_steps", best_rotation)},
                         "paired_grounded_minus_centroid": cluster_interval(per_species["grounded"] - per_species["centered_centroid"]),
                         "mean_active_atoms": float((coefficients > 1.e-6).sum(axis=-1).mean()),
                         "mean_residual_energy_fraction": float((np.square(remainder).sum(axis=-1) / np.square(dense).sum(axis=-1)).mean()),
                         "coefficient_support_jaccard_by_species": jaccard_codes(coefficients).tolist(),
                         "per_species_ap": {name: values.tolist() for name, values in per_species.items()}}
    return report


def pair_folds(parts):
    pairs = [(a, b) for a, b in combinations(range(len(parts)), 2) if parts[a] != parts[b]]
    shuffled = np.random.default_rng(2631).permutation(len(pairs))
    pivot = len(pairs) // 2
    return [pairs[i] for i in shuffled[:pivot]], [pairs[i] for i in shuffled[pivot:]]


def edit_cases(annotations, blocked, pairs, split):
    selected = annotations[split, 16:][~blocked[split]]
    classes = np.arange(len(annotations))[split]
    labels = np.broadcast_to(classes[:, None], blocked[split].shape)[~blocked[split]]
    development = annotations[DEVELOPMENT, :16].reshape(-1, annotations.shape[-1])
    for a, b in pairs:
        first, second = selected[:, a], selected[:, b]
        joint = (first == 1) & (second == 1)
        known = (first >= 0) & (second >= 0)
        both_unseen = not np.any((development[:, a] == 1) & (development[:, b] == 1))
        for species in classes:
            same = labels == species
            relevant = joint & same
            negatives = ((first == 0) & (second == 1) & same, (first == 1) & (second == 0) & same, joint & ~same)
            if relevant.sum() >= 2 and all(mask.any() for mask in negatives):
                yield {"species": int(species), "pair": (a, b), "joint_unobserved_development_support": both_unseen,
                       "known": known, "relevant": relevant, "negatives": negatives}


def attribute_derangements(parts):
    rng = np.random.default_rng(9084)
    selections = []
    for _ in range(ROTATIONS):
        mapping = np.arange(len(parts))
        for part in sorted(set(parts)):
            group = np.flatnonzero(np.array(parts) == part)
            if len(group) < 2:
                raise ValueError("Within-part shuffling requires two or more concepts")
            order = rng.permutation(group)
            mapping[order] = np.roll(order, 1)
        selections.append(mapping)
    return selections


def edit_scores(gallery, base, direction, gamma, case):
    scores = gallery @ (base + gamma * direction).T
    correct = scores[case["relevant"]]
    outcomes = []
    for mask in case["negatives"]:
        difference = correct[:, None] - scores[mask][None]
        outcomes.append(float(np.mean((difference > 0.) + .5 * (difference == 0.))))
    judged = scores[case["known"]].T
    truth = np.broadcast_to(case["relevant"][case["known"]], judged.shape)
    ap = average_precision(judged, truth)
    return np.array([float(ap.mean()), *outcomes])


def complete_prompt(case, vocabulary, subject):
    first, second = (vocabulary[i]["modifier"].removeprefix("with ") for i in case["pair"])
    return f"a photo of a {subject} with {first} and {second}"


def encode_full_queries(checkpoint, cases, vocabulary, names, cached_generic):
    base = "a photo of a bird"
    prompts = {base}
    for case in cases:
        prompts.add(complete_prompt(case, vocabulary, "bird"))
        prompts.add(complete_prompt(case, vocabulary, names[case["species"]]))
    ordered = sorted(prompts)
    model, processor, _ = load_model_and_processor(checkpoint, local_files_only=True)
    vectors = dict(zip(ordered, encode_texts(model, processor, ordered).cpu().numpy()))
    if not np.allclose(vectors[base], cached_generic, atol=2.e-5):
        raise ValueError("Fresh text features do not reproduce the cached embedding contract")
    return vectors


def evaluate_edits(images, annotations, atoms, vocabulary, blocked, choices, names, checkpoint, generic):
    parts = [row["part"] for row in vocabulary]
    left, right = pair_folds(parts)
    training = images[DEVELOPMENT, :16]
    background = unit(training.reshape(-1, images.shape[-1]).mean(axis=0))
    dev_raw = support_draws(training, 5)
    dev_gallery = images[DEVELOPMENT, 16:][~blocked[DEVELOPMENT]]
    dev_cases = list(edit_cases(annotations, blocked, left, DEVELOPMENT))
    cases = list(edit_cases(annotations, blocked, right, TEST))
    language = encode_full_queries(checkpoint, [*dev_cases, *cases], vocabulary, names, generic)
    dev_vectors = {}
    for species in range(12):
        outside = np.arange(12) != species
        other = unit(training[outside].mean(axis=(0, 1)))
        centered = dev_raw[:, species] - other
        code = fit_code(centered, atoms)[choices[5, "semantic"]][1]
        grounded, _ = grounded_atoms(training[outside], annotations[DEVELOPMENT, :16][outside], atoms)
        dev_vectors[species] = unit(centered), unit(code), grounded
    dev_grid = defaultdict(list)
    for case in dev_cases:
        a, b = case["pair"]
        direction = unit(atoms[a] + atoms[b])
        full = unit(language[complete_prompt(case, vocabulary, "bird")] - generic)
        centroid, code, grounded = dev_vectors[case["species"]]
        grounded_direction = unit(grounded[a] + grounded[b])
        for kind, bank, offset in zip(EDIT_METHODS, (centroid, code, centroid, centroid), (direction, direction, full, grounded_direction)):
            for strength in STRENGTHS:
                dev_grid[kind, strength].append(edit_scores(dev_gallery, bank, offset, strength, case)[0])
    objectives = {key: float(np.mean(values)) for key, values in dev_grid.items()}
    strength = {kind: max(STRENGTHS, key=lambda value: objectives[kind, value]) for kind in EDIT_METHODS}
    raw = support_draws(images[TEST, :16], 5)
    centered = raw - background
    composed = fit_code(centered, atoms)[choices[5, "semantic"]][1]
    centered, composed = unit(centered), unit(composed)
    gallery = images[TEST, 16:][~blocked[TEST]]
    shuffles = attribute_derangements(parts)
    grounded, coverage = grounded_atoms(training, annotations[DEVELOPMENT, :16], atoms)
    details = []
    for case in cases:
        species = case["species"]
        a, b = case["pair"]
        direction = unit(atoms[a] + atoms[b])
        full = unit(language[complete_prompt(case, vocabulary, "bird")] - generic)
        named = language[complete_prompt(case, vocabulary, names[species])]
        offsets = [unit(atoms[permutation[a]] + atoms[permutation[b]]) for permutation in shuffles]
        grounded_direction = unit(grounded[a] + grounded[b])
        grounded_offsets = [unit(grounded[permutation[a]] + grounded[permutation[b]]) for permutation in shuffles]
        reference = centered[:, species - 12]
        results = {"attribute_only": edit_scores(gallery, np.zeros((1, len(direction))), direction, 1., case),
                   "named_species_whole_prompt": edit_scores(gallery, named[None, :], direction, 0., case),
                   "centroid_whole_phrase": edit_scores(gallery, reference, full, strength["centroid_whole_phrase"], case),
                   "centroid_grounded": edit_scores(gallery, reference, grounded_direction, strength["centroid_grounded"], case),
                   "centroid_grounded_shuffled": np.stack([edit_scores(gallery, reference, offset, strength["centroid_grounded"], case)
                                                          for offset in grounded_offsets]).mean(axis=0)}
        for kind, vectors in (("centroid", centered), ("semantic", composed)):
            base = vectors[:, species - 12]
            results[f"{kind}_unedited"] = edit_scores(gallery, base, direction, 0., case)
            results[f"{kind}_named"] = edit_scores(gallery, base, direction, strength[kind], case)
            results[f"{kind}_shuffled"] = (np.stack([edit_scores(gallery, base, offset, strength[kind], case) for offset in offsets]).mean(axis=0)
                                           if strength[kind] else results[f"{kind}_unedited"])
        details.append({key: case[key] for key in ("species", "pair", "joint_unobserved_development_support")} |
                       {"relevant": int(case["relevant"].sum()), "gallery": int(case["known"].sum()),
                        "hard_negatives": [int(n.sum()) for n in case["negatives"]],
                        "measures": {name: scores.tolist() for name, scores in results.items()}})
    return {"development_cases": len(dev_cases), "development_pairs": left, "held_out_pairs": right,
            "development_strengths": strength, "full_query_encodings": len(language),
            "grounding_development_species_by_attribute": coverage.tolist(),
            "development_grid": {f"{key[0]}_{key[1]:g}": value for key, value in objectives.items()},
            "metrics": ["ap", "accuracy_against_missing_first", "accuracy_against_missing_second", "accuracy_against_wrong_species"],
            "held_out": edit_summary(details),
            "unobserved_development_support": edit_summary([row for row in details if row["joint_unobserved_development_support"]]),
            "case_results": details}


def edit_summary(rows):
    summary = {"cases": len(rows), "species": len({row["species"] for row in rows}), "attribute_pairs": len({tuple(row["pair"]) for row in rows})}
    if not rows:
        return summary
    groups = defaultdict(list)
    for row in rows:
        groups[row["species"]].append(row["measures"])
    by_method = {name: np.stack([np.mean([row[name] for row in group], axis=0) for group in groups.values()])
                 for name in rows[0]["measures"]}
    summary["species_macro_measures"] = {name: scores.mean(axis=0).tolist() for name, scores in by_method.items()}
    block = {}
    comparisons = (("semantic_named", "semantic_shuffled"), ("semantic_named", "semantic_unedited"),
                   ("centroid_named", "centroid_shuffled"), ("semantic_named", "centroid_named"),
                   ("centroid_named", "centroid_whole_phrase"), ("centroid_named", "named_species_whole_prompt"),
                   ("centroid_grounded", "centroid_grounded_shuffled"), ("centroid_grounded", "centroid_named"),
                   ("centroid_grounded", "centroid_whole_phrase"))
    for first, second in comparisons:
        difference = by_method[first] - by_method[second]
        block[f"{first}_minus_{second}"] = [cluster_interval(col) for col in difference.T]
    summary["paired_95pct_intervals"] = block
    return summary


def main():
    manifest = SOURCE / "cub_manifest.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    records = metadata["records"]
    if len({record["sha256"] for record in records}) != 1536 or any(
        record["name"] != metadata["names"][i // 32] or record["train"] != (i % 32 < 16) or
        record["fold"] != ("dev" if i // 32 < 12 else "test") for i, record in enumerate(records)
    ):
        raise ValueError("Frozen CUB manifest does not match the protocol splits")
    feature_paths = {name: SOURCE / f"features_{name}.npz" for name in ("clip", "siglip")}
    features = {}
    for name, path in feature_paths.items():
        with np.load(path) as file:
            features[name] = dict(file)
    blocked = np.logical_or.reduce([near_neighbors(data) for data in features.values()])
    raw_labels = features["clip"]["attributes"].reshape(48, 32, -1)
    if not np.array_equal(raw_labels, features["siglip"]["attributes"].reshape(raw_labels.shape)):
        raise ValueError("Backbone annotation alignment differs")
    raw_vocabulary = list(metadata["modifiers"].items())
    training_labels = raw_labels[DEVELOPMENT, :16]
    keep = (((training_labels == 1).sum(axis=(0, 1)) >= MIN_DEVELOPMENT_LABELS) &
            ((training_labels == 0).sum(axis=(0, 1)) >= MIN_DEVELOPMENT_LABELS))
    vocabulary = [{"cub_attribute_id": int(key), "modifier": phrase, "part": phrase.rsplit(" ", 1)[-1]}
                  for (key, phrase), present in zip(raw_vocabulary, keep) if present]
    output = {"protocol": "CUB official support and gallery image split, separate development species and attribute-combination keys",
              "condition": "Research diagnostic of global frozen representations with known species and prompted part colors",
              "manifest_sha256": sha(manifest), "feature_sha256": {name: sha(path) for name, path in feature_paths.items()},
              "model_revisions": metadata["model_revisions"], "removed_similarity_screen": int(blocked.sum()),
              "species": metadata["names"], "vocabulary": vocabulary, "support_seeds": DRAW_SEEDS, "models": {}}
    for name, data in features.items():
        start = time.perf_counter()
        images = data["images"].reshape(48, 32, -1)
        atoms = unit(data["attr_text"][keep] - data["generic"])
        annotations = raw_labels[:, :, keep]
        choices, development = development_choices(images, atoms, annotations, blocked)
        identities = test_identities(images, data["species_text"], atoms, annotations, blocked, choices, development)
        print(name, "identity mAP", {k: round(v, 4) for k, v in identities[5]["macro_ap"].items() if not k.startswith("rotated_")}, flush=True)
        edits = evaluate_edits(images, annotations, atoms, vocabulary, blocked, choices, metadata["names"],
                               metadata["model_revisions"][name][0], data["generic"])
        output["models"][name] = {"identity_retrieval": identities, "named_edits": edits, "replay_seconds": time.perf_counter() - start}
        print(name, "edit cases", edits["held_out"]["cases"], "seconds", round(time.perf_counter() - start, 2), flush=True)
    OUTPUT.write_text(json.dumps(output, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
