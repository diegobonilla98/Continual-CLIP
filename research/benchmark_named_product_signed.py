import json
from itertools import combinations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, encode_images, encode_texts, load_model_and_processor
from research.benchmark_named_product import CATALOG, DESIGNS
from research.benchmark_named_product_background_swap import MASKS, REGIONS, TEXT, prepare
from research.benchmark_named_product_composition import CONTROLS, SIBLING_ATTRIBUTES, average_precision, projected_scores
from research.cohort_review import canonical_json, digest
from research.validate_cohort import require
from retrieval import unit


OUTPUT = Path(__file__).with_name("named_product_signed_results.json")
SHOT_COUNTS = (1, 3, 5)
EPSILON = 1.e-7


def perpendicular(vectors, category):
    return vectors - (vectors @ category)[..., None] * category


def solve_cone(atoms, support):
    atoms, support = np.asarray(atoms, dtype=np.float64), np.asarray(support, dtype=np.float64)
    reconstruction = np.zeros_like(support)
    residual = np.sum(support**2, axis=1)
    for count in range(1, atoms.shape[1] + 1):
        for subset in combinations(range(atoms.shape[1]), count):
            chosen = atoms[:, subset]
            weights = np.linalg.lstsq(chosen, support.T, rcond=None)[0].T
            candidate = np.maximum(weights, 0.) @ chosen.T
            error = np.sum((support - candidate)**2, axis=1)
            improved = (error < residual) & np.all(weights >= -1.e-10, axis=1)
            reconstruction[improved] = candidate[improved]
            residual[improved] = error[improved]
    return reconstruction


def direction_scores(gallery, directions, fallback):
    length = np.linalg.norm(directions, axis=1)
    active = length > EPSILON
    scores = np.broadcast_to(fallback, (len(directions), len(gallery))).copy()
    scores[active] = (directions[active] / length[active, None]) @ gallery.T
    return scores, active


def ranking(scorer, labels):
    scores, active = scorer
    ap = average_precision(scores, labels)
    return {"ap": float(ap.mean()), "active": int(active.sum()), "trials": len(active),
            "active_ap": float(ap[active].mean()) if active.any() else None}


def evaluate(pool, vectors, texts, category, atoms):
    bases, singular, _ = np.linalg.svd(atoms["target"], full_matrices=False)
    basis = bases[:, singular > EPSILON][None, ...]
    gallery_folds = []
    positives, controls = sorted(pool["positive"]), pool["control"]
    for held_out in combinations(positives, 2):
        items = sorted([*held_out, *controls])
        relevant = np.array([key in held_out for key in items])
        gallery = np.stack([vectors[key] for key in items])
        text_scores = {key: gallery @ text for key, text in texts.items()}
        fallback = text_scores["real_name"]
        eligible = [key for key in positives if key not in held_out]
        values = {}
        for n in SHOT_COUNTS:
            centroids = unit(np.stack([np.stack([vectors[key] for key in chosen]).mean(axis=0)
                                       for chosen in combinations(eligible, n)])).astype(np.float64)
            centered = perpendicular(centroids, category)
            project, retained = projected_scores(gallery, centered, basis, fallback.astype(np.float64))
            scores = {"dense_centroid": direction_scores(gallery, centroids, fallback),
                      "category_centered_centroid": direction_scores(gallery, centered, fallback),
                      "unsigned_target": (project[0], retained[0] > EPSILON**2)}
            scores.update({f"{name}_cone": direction_scores(gallery, solve_cone(directions, centered), fallback)
                           for name, directions in atoms.items()})
            values[str(n)] = {name: ranking(scored, relevant) for name, scored in scores.items()}
        gallery_folds.append({"held_out": held_out, "text": {name: float(average_precision(score, relevant))
                                                            for name, score in text_scores.items()}, "shots": values})
    summaries = {}
    for n in map(str, SHOT_COUNTS):
        record = {}
        for name in gallery_folds[0]["shots"][n]:
            series = [fold["shots"][n][name] for fold in gallery_folds]
            active, trials = sum(row["active"] for row in series), sum(row["trials"] for row in series)
            record[name] = {"fold_macro_ap": float(np.mean([row["ap"] for row in series])),
                            "active": active, "trials": trials, "active_fraction": active / trials,
                            "active_ap": sum(row["active"] * row["active_ap"] for row in series if row["active"]) / active
                            if active else None}
        summaries[n] = record
    return {"folds": gallery_folds, "means": summaries,
            "text_ap": {name: float(np.mean([fold["text"][name] for fold in gallery_folds])) for name in texts}}


def run_condition(model, processor, design, pool, images, sibling):
    prompts = design["prompts"]
    target = prompts["attributes"]
    control = sibling["texts"]
    require(len(target) == len(control) == 3, "Use three target and three sibling attributes")
    language = encode_texts(model, processor, [*(prompts[name] for name in TEXT), *target, *control]).cpu().numpy()
    text = dict(zip(TEXT, language))
    text["attribute_mean"] = unit(language[3:6].mean(axis=0))
    category = np.asarray(text["coarse"], dtype=np.float64)
    category /= np.linalg.norm(category)
    target_atoms, sibling_atoms = [perpendicular(group, category).T for group in (language[3:6], language[6:])]
    atoms = {"target": target_atoms, "reversed": -target_atoms, "sibling": sibling_atoms}
    return {view: evaluate(pool, dict(zip(images, encode_images(model, processor, [row[view] for row in images.values()]).cpu().numpy())),
                           text, category, atoms) for view in ("full", "neutral")}


def main():
    inventory, regions, masks = (json.loads(path.read_bytes()) for path in (CATALOG, REGIONS, MASKS))
    require(masks["region_sha256"] == digest(regions), "Development image regions changed")
    tasks = [(path.name, *prepare(path, inventory, regions, masks)) for path, _ in DESIGNS]
    result = {"schema": 1, "status": "exploratory_development_only", "masks_sha256": digest(masks),
              "shot_counts": SHOT_COUNTS, "sibling_attributes": SIBLING_ATTRIBUTES, "models": {}}
    for name in CHECKPOINTS:
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        outcomes = {}
        for filename, design, pool, images in tasks:
            sibling = CONTROLS[filename]
            scored = run_condition(model, processor, design, pool, images, SIBLING_ATTRIBUTES[sibling])
            outcomes[design["target"]] = {"design_sha256": digest(design), "sibling_control": sibling, "views": scored}
            for view, entry in scored.items():
                print(name, design["target"], view, {method: (round(stats["fold_macro_ap"], 3), round(stats["active_fraction"], 3))
                      for method, stats in entry["means"]["5"].items()}, flush=True)
        result["models"][name] = {"embedding_space": model.retrieval_space, "targets": outcomes}
        del model
    OUTPUT.write_bytes(canonical_json(result))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
