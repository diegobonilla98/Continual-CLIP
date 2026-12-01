import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, encode_images, encode_texts, load_model_and_processor
from research.benchmark_named_product import BETA, CATALOG, DESIGNS, IMAGE_MEMORY_METHODS, MEDIA_ROOT, WEIGHT, aggregate, measure, reviewed_pool
from research.benchmark_named_product_context import REGIONS, SHOTS, TEXT
from research.cohort_review import canonical_json, digest
from research.validate_cohort import require
from retrieval import score_catalog, unit


MASKS = Path(__file__).with_name("named_product_background_masks.json")
OUTPUT = Path(__file__).with_name("named_product_background_swap_results.json")
COLORS = {"neutral": (150, 150, 150), "warm": (165, 146, 128), "cool": (132, 155, 172)}
VIEW_PAIRS = {
    "full_images": ("full", "full"),
    "neutral_gallery": ("full", "neutral"),
    "neutral_both": ("neutral", "neutral"),
    "warm_gallery": ("full", "warm"),
    "cool_gallery": ("full", "cool"),
    "warm_target_cool_control": ("full", ("warm", "cool")),
    "cool_target_warm_control": ("full", ("cool", "warm")),
}


def foreground_mask(photo, polygon, reference_size):
    width, height = photo.size
    source_width, source_height = reference_size
    require(len(polygon) >= 3 and all(0 <= x <= source_width and 0 <= y <= source_height for x, y in polygon),
            "A foreground polygon leaves its source image")
    points = [(round(x * width / source_width), round(y * height / source_height)) for x, y in polygon]
    mask = Image.new("L", photo.size)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    count = mask.histogram()[255]
    require(0 < count < width * height, "Each photo needs foreground and background pixels")
    return mask


def make_views(photo, polygon, reference_size):
    mask = foreground_mask(photo, polygon, reference_size)
    return {"full": photo, **{name: Image.composite(photo, Image.new("RGB", photo.size, color), mask)
                              for name, color in COLORS.items()}}


def prepare(design_path, inventory, regions, specification):
    design = json.loads(design_path.read_bytes())
    photos, pool = reviewed_pool(design, inventory, MEDIA_ROOT)
    require(regions["datasets"][design_path.name]["design_sha256"] == digest(design), "The original development design changed")
    masks = specification["datasets"][design_path.name]
    require(masks.keys() == photos.keys(), "Every development photo needs an audited polygon")
    require(all(masks[row["id"]]["sha256"] == row["sha256"] for row in design["photos"]), "A mask refers to changed source bytes")
    views = {key: make_views(photo, masks[key]["polygon"], specification["reference_size"]) for key, photo in photos.items()}
    return design, pool, views


def gallery_vectors(candidates, grades, views, specification):
    if isinstance(specification, str):
        return np.stack([views[specification][key] for key in candidates])
    target, control = specification
    return np.stack([views[target if grade >= 2 else control][key] for key, grade in zip(candidates, grades)])


def gap_values(scores, grades):
    return (scores[grades >= 2, None] - scores[None, grades == 0]).ravel()


def strict_reversals(first, second, grades):
    gap_one, gap_two = gap_values(first, grades), gap_values(second, grades)
    return float(np.mean(np.sign(gap_one) * np.sign(gap_two) < 0))


def evaluate(pool, views, prompts):
    positives, controls = sorted(pool["positive"]), pool["control"]
    trials = []
    for targets in combinations(positives, 2):
        gallery_ids = sorted((*targets, *controls))
        grades = np.array([3 if key in targets else 0 for key in gallery_ids])
        galleries = {name: gallery_vectors(gallery_ids, grades, views, spec) for name, (_, spec) in VIEW_PAIRS.items()}
        mean_by_view = {}
        reversals = {}
        for name, prompt in prompts.items():
            scored = {view: vectors @ prompt for view, vectors in galleries.items()}
            mean_by_view[name] = {view: measure(scores, grades) for view, scores in scored.items()}
            reversals[name] = strict_reversals(scored["warm_target_cool_control"], scored["cool_target_warm_control"], grades)
        eligible = [key for key in positives if key not in targets]
        for method in IMAGE_MEMORY_METHODS:
            measurements = {name: [] for name in galleries}
            reversal_trials = []
            for enrolled in combinations(eligible, SHOTS):
                supports = {name: (np.stack([views[name][key] for key in enrolled]),) for name in ("full", "neutral")}
                scored = {name: score_catalog(vectors, prompts["real_name"], supports[VIEW_PAIRS[name][0]], method, WEIGHT, BETA)
                          for name, vectors in galleries.items()}
                for name, row in scored.items():
                    measurements[name].append(measure(row, grades))
                reversal_trials.append(strict_reversals(scored["warm_target_cool_control"], scored["cool_target_warm_control"], grades))
            mean_by_view[method] = {name: aggregate(rows) for name, rows in measurements.items()}
            reversals[method] = float(np.mean(reversal_trials))
        trials.append({"held_out": targets, "metrics": mean_by_view, "background_swap_reversal_rate": reversals})
    return {
        "gallery_pairs": len(trials),
        "means": {method: {view: aggregate([trial["metrics"][method][view] for trial in trials]) for view in VIEW_PAIRS}
                  for method in (*prompts, *IMAGE_MEMORY_METHODS)},
        "background_swap_reversal_rate": aggregate([trial["background_swap_reversal_rate"] for trial in trials]),
        "folds": trials,
    }


def model_scores(model, processor, design, pool, images):
    texts = design["prompts"]
    language = encode_texts(model, processor, [*(texts[key] for key in TEXT), *texts["attributes"]]).cpu().numpy()
    prompts = dict(zip(TEXT, language))
    prompts["attribute_composition"] = unit(language[len(TEXT):].mean(axis=0))
    views = {name: dict(zip(images, encode_images(model, processor, [item[name] for item in images.values()]).cpu().numpy()))
             for name in ("full", *COLORS)}
    return evaluate(pool, views, prompts)


def main():
    inventory = json.loads(CATALOG.read_bytes())
    regions = json.loads(REGIONS.read_bytes())
    specification = json.loads(MASKS.read_bytes())
    require(specification["schema"] == 1 and specification["status"] == "exploratory_manual_silhouettes_before_scoring",
            "Use the frozen development silhouettes")
    require(specification["region_sha256"] == digest(regions) and specification["reference_size"] == regions["reference_size"],
            "The source coordinates changed")
    buckets = [prepare(path, inventory, regions, specification) for path, _ in DESIGNS]
    result = {"schema": 1, "status": "exploratory_development_only", "masks_sha256": digest(specification), "shots": SHOTS,
              "luminance": {name: ImageOps.grayscale(Image.new("RGB", (1, 1), rgb)).getpixel((0, 0)) for name, rgb in COLORS.items()},
              "colors": COLORS, "view_pairs": VIEW_PAIRS, "weight": WEIGHT, "beta": BETA, "models": {}}
    for name in CHECKPOINTS:
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        records = {}
        for design, pool, images in buckets:
            results = model_scores(model, processor, design, pool, images)
            records[design["target"]] = results
            choices = ("full_images", "neutral_gallery", "neutral_both", "warm_target_cool_control", "cool_target_warm_control")
            print(name, design["target"], {method: [round(results["means"][method][view]["ap"], 3) for view in choices]
                  for method in ("real_name", "detailed", "centroid", "blend")}, flush=True)
        result["models"][name] = {"embedding_space": model.retrieval_space, "targets": records}
        del model
    OUTPUT.write_bytes(canonical_json(result))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
