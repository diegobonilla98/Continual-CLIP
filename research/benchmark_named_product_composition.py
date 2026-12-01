import json
from itertools import combinations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, encode_images, encode_texts, load_model_and_processor
from research.benchmark_named_product import CATALOG, DESIGNS
from research.benchmark_named_product_background_swap import MASKS, REGIONS, SHOTS, TEXT, prepare
from research.cohort_review import canonical_json, digest
from research.validate_cohort import require
from retrieval import unit


OUTPUT = Path(__file__).with_name("named_product_composition_controls.json")
SEED = 51173
ROTATIONS = 128
SIBLING_ATTRIBUTES = {
    "macbook-air-m2": {
        "evidence": "https://www.apple.com/newsroom/2022/06/apple-unveils-all-new-macbook-air-supercharged-by-the-new-m2-chip/",
        "texts": (
            "a photo of a thin flat-sided aluminum Apple laptop",
            "a photo of an Apple laptop with a centered display notch around its camera",
            "a photo of an Apple laptop with black keycaps",
        ),
    },
    "skoda-enyaq-original": {
        "evidence": "https://www.skoda-storyboard.com/en/press-kits/enyaq-world-premiere/exterior-illuminated-crystal-face-large-wheels-and-numerous-crystalline-elements/",
        "texts": (
            "a photo of a Škoda electric SUV with a large hexagonal grille and vertical grille slats",
            "a photo of a Škoda electric SUV with angular headlamps next to the upper corners of its grille",
            "a photo of a Škoda electric SUV with an elongated roofline and crystalline rear lamps",
        ),
    },
    "kia-ev9": {
        "evidence": "https://www.kiamedia.com/us/es/media/pressreleases/20050/the-kia-ev9-revealed-groundbreaking",
        "texts": (
            "a photo of a long three-row electric SUV with a boxy roof and angular wheel arches",
            "a photo of an electric SUV with tall vertical front headlamps and small cube lamps alongside",
            "a photo of an electric SUV with slim bent taillights that branch inward at the rear corners",
        ),
    },
}
CONTROLS = {
    "named_product_diagnostic_design.json": "macbook-air-m2",
    "elroq_diagnostic_design.json": "skoda-enyaq-original",
    "ioniq9_diagnostic_design.json": "kia-ev9",
}


def category_preserving_rotations(directions, coarse, count=ROTATIONS, seed=SEED):
    coarse = np.asarray(coarse, dtype=np.float64)
    coarse = coarse / np.linalg.norm(coarse)
    directions = np.asarray(directions, dtype=np.float64)
    component = coarse[:, None] * (coarse @ directions)
    residual = directions - component
    _, coefficients = np.linalg.qr(residual, mode="reduced")
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((count, *residual.shape))
    noise -= np.einsum("d,bdr->br", coarse, noise)[:, None, :] * coarse[None, :, None]
    basis, triangular = np.linalg.qr(noise, mode="reduced")
    signs = np.where(np.diagonal(triangular, axis1=-2, axis2=-1) < 0., -1., 1.)
    basis *= signs[:, None, :]
    rotated = component + basis @ coefficients
    require(np.allclose(rotated.swapaxes(-1, -2) @ rotated, directions.T @ directions, atol=1.e-12, rtol=0.)
            and np.allclose(np.einsum("d,bdr->br", coarse, rotated), coarse @ directions, atol=1.e-12, rtol=0.),
            "Rotations must preserve the attribute Gram matrix and the category coefficients")
    return rotated


def projected_scores(gallery, centroids, bases, fallback):
    gallery_coordinates = np.einsum("id,bdr->bir", gallery, bases)
    support_coordinates = np.einsum("sd,bdr->bsr", centroids, bases)
    lengths = np.linalg.norm(support_coordinates, axis=2)
    raw = np.einsum("bir,bsr->bsi", gallery_coordinates, support_coordinates)
    normalized = np.broadcast_to(fallback, raw.shape).copy()
    np.divide(raw, lengths[:, :, None], out=normalized, where=lengths[:, :, None] > 1.e-7)
    return normalized, lengths**2


def average_precision(scores, positive):
    rank = np.argsort(-scores, axis=-1, kind="stable")
    matches = positive[rank]
    precision = matches.cumsum(axis=-1) / np.arange(1, len(positive) + 1)
    return np.sum(precision * matches, axis=-1) / positive.sum()


def evaluate(pool, features, prompts, semantic_bases, rotation_bases):
    trials = []
    random_ap, random_energy = [], []
    positives, controls = sorted(pool["positive"]), sorted(pool["control"])
    for held_out in combinations(positives, 2):
        ids = sorted([*held_out, *controls])
        label = np.array([key in held_out for key in ids])
        gallery = np.stack([features[key] for key in ids])
        eligible = [key for key in positives if key not in held_out]
        centroids = unit(np.stack([np.stack([features[key] for key in support]).mean(axis=0)
                                   for support in combinations(eligible, SHOTS)]))
        fallback = gallery @ prompts["real_name"]
        predictions, retained = projected_scores(gallery, centroids, semantic_bases, fallback.astype(np.float64))
        rotated, rotated_energy = projected_scores(gallery, centroids, rotation_bases, fallback.astype(np.float64))
        random_ap.append(average_precision(rotated, label).mean(axis=1))
        random_energy.append(rotated_energy.mean(axis=1))
        scores = {key: float(average_precision(gallery @ text, label)) for key, text in prompts.items()}
        scores["centroid"] = float(average_precision(centroids @ gallery.T, label).mean())
        semantic_ap = average_precision(predictions, label).mean(axis=1).tolist()
        methods = ("target_projection", "sibling_projection")
        trials.append({"held_out": held_out, "ap": {**scores, **dict(zip(methods, semantic_ap))},
                       "energy_retained": dict(zip(methods, retained.mean(axis=1).tolist()))})
    ap = {key: float(np.mean([fold["ap"][key] for fold in trials])) for key in trials[0]["ap"]}
    energy = {key: float(np.mean([fold["energy_retained"][key] for fold in trials])) for key in trials[0]["energy_retained"]}
    rotated_means = np.stack(random_ap).mean(axis=0)
    lower = float(np.mean(rotated_means < ap["target_projection"] - 1.e-12))
    tied = float(np.mean(np.isclose(rotated_means, ap["target_projection"], rtol=0., atol=1.e-12)))
    return {"mean_ap": ap, "mean_energy_retained": energy, "rotation_mean_ap": rotated_means.tolist(),
            "rotation_mean_energy_retained": np.stack(random_energy).mean(axis=0).tolist(),
            "rotation_median_ap": float(np.median(rotated_means)),
            "rotation_95th_percentile_ap": float(np.quantile(rotated_means, .95)),
            "fraction_rotations_ranked_below_target": lower + .5 * tied, "folds": trials}


def compare(model, processor, design, pool, images, sibling):
    text = design["prompts"]
    count = len(text["attributes"])
    require(count == len(sibling["texts"]), "Use as many hard-sibling attributes as target attributes")
    language = encode_texts(model, processor, [*(text[key] for key in TEXT), *text["attributes"], *sibling["texts"]]).cpu().numpy()
    prompts = dict(zip(TEXT, language))
    attributes, contrast = language[len(TEXT):len(TEXT) + count], language[len(TEXT) + count:]
    prompts["attribute_text"] = unit(attributes.mean(axis=0))
    prompts["sibling_text"] = unit(contrast.mean(axis=0))
    semantic = np.stack(((attributes - prompts["coarse"]).T, (contrast - prompts["coarse"]).T))
    rotated = category_preserving_rotations(semantic[0], prompts["coarse"])
    bases, singular, _ = np.linalg.svd(semantic, full_matrices=False)
    rotation_bases, _, _ = np.linalg.svd(rotated, full_matrices=False)
    require(np.min(singular) > 1.e-6, "Target and sibling attributes must span the same dimension")
    return {name: evaluate(pool, dict(zip(images, encode_images(model, processor, [views[name] for views in images.values()]).cpu().numpy())),
                           prompts, bases, rotation_bases) for name in ("full", "neutral")}


def main():
    inventory, regions, masks = (json.loads(path.read_bytes()) for path in (CATALOG, REGIONS, MASKS))
    require(masks["region_sha256"] == digest(regions), "Development photo regions changed")
    groups = [(path.name, *prepare(path, inventory, regions, masks)) for path, _ in DESIGNS]
    output = {"schema": 1, "status": "exploratory_development_only", "masks_sha256": digest(masks),
              "rotations": ROTATIONS, "seed": SEED, "shots": SHOTS, "sibling_attributes": SIBLING_ATTRIBUTES, "models": {}}
    for name in CHECKPOINTS:
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        targets = {}
        for filename, design, pool, images in groups:
            control = CONTROLS[filename]
            views = compare(model, processor, design, pool, images, SIBLING_ATTRIBUTES[control])
            targets[design["target"]] = {"design_sha256": digest(design), "sibling_control": control, "views": views}
            for visual, results in views.items():
                print(name, design["target"], visual, {key: round(value, 3) for key, value in results["mean_ap"].items()},
                      "rotation median and 95th percentile", round(results["rotation_median_ap"], 3),
                      round(results["rotation_95th_percentile_ap"], 3), flush=True)
        output["models"][name] = {"embedding_space": model.retrieval_space, "targets": targets}
        del model
    OUTPUT.write_bytes(canonical_json(output))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
