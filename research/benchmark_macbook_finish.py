import json
from itertools import combinations
from pathlib import Path

import numpy as np
import requests
from PIL import ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, encode_images, encode_texts, load_model_and_processor
from research.benchmark_named_product import BETA, CATALOG, DESIGN, MEDIA_ROOT, WEIGHT, aggregate, measure, reviewed_pool
from research.cohort_review import canonical_json, digest
from research.prepare_product_inbox import FREE_LICENSE
from research.public_photo_wave import load_original
from research.scan_product_candidates import USER_AGENT
from research.validate_cohort import require
from retrieval import open_image, score_catalog


SELECTION = Path(__file__).with_name("macbook_finish_design.json")
OUTPUT = Path(__file__).with_name("macbook_finish_results.json")
SOURCE = Path("D:/hf/macbook_finish_screen")
FINISHES = {"indigo": "neo-indigo", "silver": "neo-silver"}
AIR_CONTROL_REPLACED = "asset-5c763f4da6a5c334cb4f"
TEXT = ("real_name", "coarse", "detailed")
MEMORY = ("centroid", "blend")
SHOT_COUNTS = (1, 2, 3, 4, 5)


def prepare():
    base = json.loads(DESIGN.read_bytes())
    selection = json.loads(SELECTION.read_bytes())
    require(selection["schema"] == 1 and selection["status"] == "exploratory_single_capture_group_frozen_before_scoring"
            and selection["base_design_sha256"] == digest(base), "The natural-finish design or its base changed")
    photos, pool = reviewed_pool(base, json.loads(CATALOG.read_bytes()), MEDIA_ROOT)
    base_rows = {row["id"]: row for row in base["photos"]}
    enrollment = sorted(selection["enrollment"])
    exclusions = set(selection["excluded_enrollment"])
    require(len(enrollment) == max(SHOT_COUNTS) and set(enrollment).isdisjoint(exclusions) and
            set(enrollment) | exclusions == set(pool["positive"]) and "indigo" not in selection["enrollment"].values(),
            "Use five disjoint non-indigo enrollment captures and record all exclusions")
    rows = {row["id"]: row for row in selection["assets"]}
    require(len(rows) == len(selection["assets"]) and rows.keys() == {*FINISHES.values(), "air-midnight", "surface-laptop-go", "surface-laptop-7"},
            "The frozen gallery assets changed")
    paired_groups = {rows[key]["group"] for key in FINISHES.values()}
    require(len(paired_groups) == 1 and {rows[key]["captured"] for key in FINISHES.values()} == {"2026-04-18"} and
            all(rows[key]["finish"] == finish for finish, key in FINISHES.items()), "Use the matched Nagoya retail pair")
    require(rows["air-midnight"]["group"] == base_rows[AIR_CONTROL_REPLACED]["group"], "The alternative Air must replace its capture group")
    air_controls = [key for key in pool["control"] if key != AIR_CONTROL_REPLACED] + ["air-midnight"]
    all_controls = air_controls + ["surface-laptop-go", "surface-laptop-7"]
    gallery_groups = paired_groups | {(rows[key] if key in rows else base_rows[key])["group"] for key in all_controls}
    require(len(gallery_groups) == 1 + len(all_controls) and gallery_groups.isdisjoint(base_rows[key]["group"] for key in enrollment),
            "A gallery source group is duplicated or crosses into enrollment")
    original_hashes = {row["sha256"] for row in base["photos"]}
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for key, row in rows.items():
            sha = row["source_sha256"]
            require(key not in photos and sha not in original_hashes and FREE_LICENSE.fullmatch(row["license"]) and row["evidence"],
                    f"Asset {key} needs unique bytes, a reusable license and provenance")
            photos[key] = open_image(load_original(session, row["media_url"], sha, SOURCE))
            original_hashes.add(sha)
    images = {key: photos[key] for key in (*enrollment, *FINISHES.values(), *all_controls)}
    return base, selection, enrollment, images, {"macbook_air": air_controls, "with_light_keyboard_surfaces": all_controls}


def score(vectors, prompts, enrollment, controls):
    arms = {}
    for finish, positive in FINISHES.items():
        names = [positive, *controls]
        gallery = np.stack([vectors[name] for name in names])
        grades = np.array([3, *([0] * len(controls))])
        text_scores = {name: gallery @ prompt for name, prompt in prompts.items()}
        text = {name: measure(values, grades) for name, values in text_scores.items()}
        rankings = {name: dict(zip(names, map(float, values), strict=True)) for name, values in text_scores.items()}
        memory = {}
        for shots in SHOT_COUNTS:
            runs = []
            for keys in combinations(enrollment, shots):
                support = (np.stack([vectors[key] for key in keys]),)
                order = {policy: score_catalog(gallery, prompts["real_name"], support, policy, WEIGHT, BETA) for policy in MEMORY}
                runs.append({"enrolled": keys, "metrics": {policy: measure(values, grades) for policy, values in order.items()}})
                if shots == len(enrollment):
                    rankings.update({policy: dict(zip(names, map(float, values), strict=True)) for policy, values in order.items()})
            memory[str(shots)] = {"means": {policy: aggregate([run["metrics"][policy] for run in runs]) for policy in MEMORY}, "subsets": runs}
        arms[finish] = {"positive": positive, "controls": controls, "text": text, "memory": memory, "scores_at_zero_and_five_shots": rankings}
    return arms


def main():
    base, selection, enrollment, images, pools = prepare()
    result = {"schema": 1, "status": "exploratory_single_capture_group", "design_sha256": digest(selection),
              "gallery_positive_groups": 1, "target": base["target"], "weight": WEIGHT, "shot_counts": SHOT_COUNTS, "models": {}}
    for name in CHECKPOINTS:
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        prompts = dict(zip(TEXT, encode_texts(model, processor, [base["prompts"][key] for key in TEXT]).cpu().numpy(), strict=True))
        views = {"rgb": images, "grayscale": {key: ImageOps.grayscale(photo).convert("RGB") for key, photo in images.items()}}
        profiles = {}
        for view, photos in views.items():
            vectors = dict(zip(photos, encode_images(model, processor, list(photos.values())).cpu().numpy(), strict=True))
            profiles[view] = {key: score(vectors, prompts, enrollment, controls) for key, controls in pools.items()}
        result["models"][name] = {"embedding_space": model.retrieval_space, "profiles": profiles}
        for view, pools_result in profiles.items():
            for pool_name, arms in pools_result.items():
                print(name, view, pool_name, {finish: [round(arm["text"]["real_name"]["ap"], 3),
                                                       round(arm["memory"]["5"]["means"]["centroid"]["ap"], 3),
                                                       round(arm["memory"]["5"]["means"]["blend"]["ap"], 3)]
                                              for finish, arm in arms.items()}, flush=True)
        del model
    OUTPUT.write_bytes(canonical_json(result))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
