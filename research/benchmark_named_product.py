import json
from collections import defaultdict
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import ImageOps

from encoder_utils import CHECKPOINTS, encode_images, encode_texts, load_model_and_processor
from research.benchmark_prospective import relevance_metrics
from research.cohort_review import canonical_json, digest, file_sha256, safe_media_path
from research.prepare_product_pilot import CATALOG, OUTPUT as MEDIA_ROOT
from research.scan_product_candidates import CUTOFF
from research.validate_cohort import require
from retrieval import open_image, score_catalog, unit


DESIGN = Path(__file__).with_name("named_product_diagnostic_design.json")
OUTPUT = Path(__file__).with_name("named_product_diagnostic_results.json")
DESIGNS = (
    (DESIGN, OUTPUT),
    (DESIGN.with_name("elroq_diagnostic_design.json"), OUTPUT.with_name("elroq_diagnostic_results.json")),
    (DESIGN.with_name("ioniq9_diagnostic_design.json"), OUTPUT.with_name("ioniq9_diagnostic_results.json")),
)
SHOT_COUNTS = (1, 3, 5)
VIEWS = ("rgb", "grayscale")
WEIGHT = 0.25
BETA = 5.5
IMAGE_MEMORY_METHODS = ("centroid", "blend", "kernel")
MEMORY_METHODS = (*IMAGE_MEMORY_METHODS, "attribute_projection")


def reviewed_pool(design, inventory, media_root):
    target = design["target"]
    provenance = design["photos"]
    require(design["schema"] == 1 and design["status"] == "exploratory_single_review", "Unexpected diagnostic design")
    names = inventory["targets"]
    controls = set(names[target]["matched_control_ids"])
    release = date.fromisoformat(names[target]["date"])
    require(CUTOFF < date.fromisoformat(design["revealed"]) <= release,
            f"The public disclosure needs to precede the capture boundary for {target}")
    require(target.casefold() in design["prompts"]["real_name"].casefold(), f"Missing real model name for {target}")
    photos = {}
    representatives = {"positive": [], "control": []}
    used_groups, used_hashes = set(), set()
    for row in provenance:
        identifier = row["id"]
        item = inventory["assets"][identifier]
        expected = names[item["category"]]["id"]
        role = "positive" if item["category"] == target else "control"
        require(row["role"] == role and (role == "positive" or expected in controls), f"Unexpected class for {identifier}")
        require(row["sha256"] == item["sha256"] and row["date"] == item["declared_capture"]
                and row["source_url"] == item["source_url"], f"Source snapshot changed: {identifier}")
        require(role == "control" or date.fromisoformat(row["date"]) >= release, f"Photo predates the capture boundary: {identifier}")
        require(identifier not in photos and row["group"] and row["group"] not in used_groups
                and row["sha256"] not in used_hashes and row["evidence"], f"Missing or repeated source: {identifier}")
        media = safe_media_path(media_root, item["path"])
        require(file_sha256(media) == row["sha256"], f"Source bytes changed: {identifier}")
        photos[identifier] = open_image(media)
        representatives[role].append(identifier)
        used_groups.add(row["group"])
        used_hashes.add(row["sha256"])
    require(len(representatives["positive"]) >= max(SHOT_COUNTS) + 2 and len(representatives["control"]) >= 2,
            "Insufficient distinct photo groups for the planned split")
    return photos, representatives


def measure(scores, grades):
    values = relevance_metrics(scores, grades)
    contrasts = scores[grades >= 2, None] - scores[None, grades == 0]
    values["pairwise_accuracy"] = float(np.mean((contrasts > 0) + 0.5 * (contrasts == 0)))
    return values


def aggregate(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def evaluate(vectors, positives, controls, prompts, attribute_basis):
    folds = []
    for held_out in combinations(sorted(positives), 2):
        gallery_ids = sorted([*held_out, *controls])
        gallery = np.stack([vectors[key] for key in gallery_ids])
        grades = np.array([3 if key in held_out else 0 for key in gallery_ids])
        text_scores = {key: measure(gallery @ feature, grades) for key, feature in prompts.items()}
        eligible = sorted(set(positives) - set(held_out))
        memory_scores = {}
        for shots in SHOT_COUNTS:
            runs = defaultdict(list)
            for enrolled in combinations(eligible, shots):
                support = (np.stack([vectors[key] for key in enrolled]),)
                centroid = unit(support[0].mean(axis=0))
                projected = attribute_basis @ (attribute_basis.T @ centroid)
                length = float(np.linalg.norm(projected))
                projection_scores = gallery @ (projected / length) if length > 1.e-7 else gallery @ prompts["real_name"]
                runs["attribute_projection"].append({**measure(projection_scores, grades), "centroid_energy_retained": length ** 2})
                for policy in IMAGE_MEMORY_METHODS:
                    scores = score_catalog(gallery, prompts["real_name"], support, policy, WEIGHT, BETA)
                    runs[policy].append(measure(scores, grades))
            memory_scores[str(shots)] = {name: aggregate(rows) for name, rows in runs.items()}
        folds.append({"held_out": held_out, "control_ids": controls, "text": text_scores, "memory": memory_scores})
    return {
        "gallery_pairs": len(folds),
        "random_order_expected_ap": float(np.mean([(1 / first + 2 / second) / 2
                                                    for first, second in combinations(range(1, len(controls) + 3), 2)])),
        "text": {key: aggregate([fold["text"][key] for fold in folds]) for key in prompts},
        "memory": {str(shots): {policy: aggregate([f["memory"][str(shots)][policy] for f in folds])
                                for policy in MEMORY_METHODS} for shots in SHOT_COUNTS},
        "folds": folds,
    }


def evaluate_model(design, photos, pool, model, processor):
    texts = design["prompts"]
    prompt_keys = ("real_name", "coarse", "detailed")
    language = encode_texts(model, processor, [*(texts[key] for key in prompt_keys), *texts["attributes"]]).cpu().numpy()
    prompts = dict(zip(prompt_keys, language))
    attributes = language[len(prompt_keys):]
    prompts["attribute_composition"] = unit(attributes.mean(axis=0))
    directions = (attributes - prompts["coarse"]).T
    basis, singular, _ = np.linalg.svd(directions, full_matrices=False)
    attribute_basis = basis[:, singular > 1.e-6]
    prompts["attribute_residual_text"] = unit(directions.mean(axis=1))
    projected_name = attribute_basis @ (attribute_basis.T @ prompts["real_name"])
    prompts["projected_real_name"] = unit(projected_name)
    views = {}
    for view in VIEWS:
        images = list(photos.values()) if view == "rgb" else [ImageOps.grayscale(im).convert("RGB") for im in photos.values()]
        features = encode_images(model, processor, images).cpu().numpy()
        views[view] = evaluate(dict(zip(photos, features)), pool["positive"], pool["control"], prompts, attribute_basis)
    return views, attribute_basis.shape[1]


def main():
    inventory = json.loads(CATALOG.read_text(encoding="utf-8"))
    cases = []
    for design_path, output_path in DESIGNS:
        design = json.loads(design_path.read_text(encoding="utf-8"))
        photos, pool = reviewed_pool(design, inventory, MEDIA_ROOT)
        result = {"schema": 1, "design_sha256": digest(design), "target": design["target"], "status": design["status"],
                  "target_groups": len(pool["positive"]), "control_groups": len(pool["control"]),
                  "weight": WEIGHT, "beta": BETA, "models": {}}
        cases.append((output_path, design, photos, pool, result))
    for name in CHECKPOINTS:
        model, processor, device = load_model_and_processor(name, local_files_only=True)
        for _, design, photos, pool, result in cases:
            views, rank = evaluate_model(design, photos, pool, model, processor)
            result["models"][name] = {"model": model.retrieval_space, "device": str(device), "attribute_rank": rank, "views": views}
            print(name, design["target"], {
                view: {"base": v["text"]["real_name"]["ap"], "centroid5": v["memory"]["5"]["centroid"]["ap"],
                       "projection5": v["memory"]["5"]["attribute_projection"]["ap"]} for view, v in views.items()}, flush=True)
        del model
    for output_path, _, _, _, result in cases:
        output_path.write_bytes(canonical_json(result))


if __name__ == "__main__":
    main()
