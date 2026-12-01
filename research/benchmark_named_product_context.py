import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageStat
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, encode_images, encode_texts, load_model_and_processor
from research.benchmark_named_product import BETA, CATALOG, DESIGNS, IMAGE_MEMORY_METHODS, MEDIA_ROOT, WEIGHT, aggregate, measure, reviewed_pool
from research.cohort_review import canonical_json, digest
from research.validate_cohort import require
from retrieval import score_catalog, unit


REGIONS = Path(__file__).with_name("named_product_context_regions.json")
OUTPUT = Path(__file__).with_name("named_product_context_results.json")
SETTINGS = {
    "full_images": ("full", "full"),
    "product_crops": ("product", "product"),
    "context_only": ("context", "context"),
    "grayscale_context_only": ("context_gray", "context_gray"),
    "mean_color_only": ("context_color", "context_color"),
    "context_enrollment": ("context", "full"),
    "context_gallery": ("full", "context"),
    "product_enrollment": ("product", "full"),
}
TEXT = ("real_name", "coarse", "detailed")
SHOTS = 5
NEUTRAL = (127, 127, 127)


def image_views(photo, region, reference_size, context_fraction):
    width, height = photo.size
    source_width, source_height = reference_size
    left, top, right, bottom = region["product_box"]
    px, py = region["context_center"]
    require(0 <= left < right <= source_width and 0 <= top < bottom <= source_height, "Product rectangle leaves its source")
    box = (round(left * width / source_width), round(top * height / source_height),
           round(right * width / source_width), round(bottom * height / source_height))
    product = photo.crop(box)
    side = round(context_fraction * min(width, height))
    x, y = round(px * width / source_width) - side // 2, round(py * height / source_height) - side // 2
    require(side >= 16 and 0 <= x <= width - side and 0 <= y <= height - side, "Context patch leaves its source")
    patch = photo.crop((x, y, x + side, y + side))
    padded_side = max(product.size)
    mean_rgb = tuple(round(channel) for channel in ImageStat.Stat(patch).mean)
    return {"full": photo, "product": ImageOps.pad(product, (padded_side, padded_side), color=NEUTRAL), "context": patch,
            "context_gray": ImageOps.grayscale(patch).convert("RGB"),
            "context_color": Image.new("RGB", patch.size, mean_rgb)}


def prepared_images(design_path, inventory, regions):
    design = json.loads(design_path.read_bytes())
    photos, pool = reviewed_pool(design, inventory, MEDIA_ROOT)
    region_set = regions["datasets"][design_path.name]
    require(region_set["design_sha256"] == digest(design), f"Development design changed: {design_path.name}")
    specifications = region_set["photos"]
    require(specifications.keys() == photos.keys(), "One photo region is required for every development image")
    require(all(specifications[row["id"]]["sha256"] == row["sha256"] for row in design["photos"]), "A region refers to changed pixels")
    images = {identifier: image_views(photo, specifications[identifier], regions["reference_size"], regions["context_short_side_fraction"])
              for identifier, photo in photos.items()}
    return design, pool, images


def evaluate_context(pool, vectors, prompts, settings=SETTINGS):
    folds = []
    positives, controls = tuple(sorted(pool["positive"])), pool["control"]
    for held_out in combinations(positives, 2):
        candidates = sorted((*held_out, *controls))
        grades = np.array([3 if key in held_out else 0 for key in candidates])
        eligible = [key for key in positives if key not in held_out]
        results = {}
        for label, (reference, gallery_view) in settings.items():
            gallery = np.stack([vectors[gallery_view][key] for key in candidates])
            text = {key: measure(gallery @ embedding, grades) for key, embedding in prompts.items()}
            trials = {method: [] for method in IMAGE_MEMORY_METHODS}
            for enrolled in combinations(eligible, SHOTS):
                support = (np.stack([vectors[reference][key] for key in enrolled]),)
                for method in trials:
                    scores = score_catalog(gallery, prompts["real_name"], support, method, WEIGHT, BETA)
                    trials[method].append(measure(scores, grades))
            results[label] = {**text, **{method: aggregate(rows) for method, rows in trials.items()}}
        folds.append({"held_out": held_out, "metrics": results})
    return {
        "gallery_pairs": len(folds),
        "random_order_expected_ap": float(np.mean([(1 / first + 2 / second) / 2
                                                   for first, second in combinations(range(1, len(controls) + 3), 2)])),
        "means": {label: {method: aggregate([fold["metrics"][label][method] for fold in folds])
                           for method in (*prompts, *IMAGE_MEMORY_METHODS)} for label in settings},
        "folds": folds,
    }


def run_model(model, processor, design, pool, images):
    texts = design["prompts"]
    language = encode_texts(model, processor, [*(texts[key] for key in TEXT), *texts["attributes"]]).cpu().numpy()
    prompts = dict(zip(TEXT, language))
    prompts["attribute_composition"] = unit(language[len(TEXT):].mean(axis=0))
    vectors = {view: dict(zip(images, encode_images(model, processor, [photo[view] for photo in images.values()]).cpu().numpy()))
               for view in ("full", "product", "context", "context_gray", "context_color")}
    return evaluate_context(pool, vectors, prompts)


def main():
    inventory = json.loads(CATALOG.read_bytes())
    regions = json.loads(REGIONS.read_bytes())
    require(regions.get("schema") == 1 and regions.get("status") == "exploratory_manual_regions_before_scoring",
            "Use the frozen exploratory region specification")
    cases = [prepared_images(path, inventory, regions) for path, _ in DESIGNS]
    result = {"schema": 1, "status": "exploratory_development_only", "regions_sha256": digest(regions),
              "shots": SHOTS, "weight": WEIGHT, "beta": BETA, "settings": SETTINGS, "models": {}}
    for name in CHECKPOINTS:
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        measurements = {}
        for design, pool, images in cases:
            scores = run_model(model, processor, design, pool, images)
            measurements[design["target"]] = scores
            print(name, design["target"], {label: {method: round(metrics[method]["ap"], 3)
                  for method in ("real_name", "detailed", "centroid", "blend")}
                  for label, metrics in scores["means"].items()}, flush=True)
        result["models"][name] = {"embedding_space": model.retrieval_space, "targets": measurements}
        del model
    OUTPUT.write_bytes(canonical_json(result))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
