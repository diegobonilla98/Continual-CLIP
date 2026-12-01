import json
from itertools import combinations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, embedding_space, encode_texts, load_model_and_processor
from research.benchmark_artemis_mission import expected_ap
from research.benchmark_prospective import CHECKPOINT_PROVENANCE, FIXED_NAME_BLEND, asset_features, support_bank
from research.benchmark_prospective import verify_checkpoint_provenance
from research.build_club_world_cup_study import END, FIXTURES, MANIFEST, MEDIA, SELECTION, START
from research.build_club_world_cup_study import fixture_days, validate_selection
from research.build_named_product_review import write_prepared_record
from research.cohort_review import canonical_json, digest
from research.documented_event import TRACK
from research.validate_cohort import require
from retrieval import route_query, score_catalog


EXPECTED_DESIGN_SHA256 = "b24a3294bb45c428c273c79bcfe42782e4310c23845d10c516bc173b666a5198"
OUTPUT = Path(__file__).with_name("club_world_cup_results.json")


def evaluate(design, selection, schedule, images, language):
    day_venues = fixture_days(schedule)
    chosen = {(row["group"], row["source_url"]): row for row in selection}
    gallery = sorted(design["gallery"], key=lambda row: row["id"])
    metadata = [chosen[row["group"], row["source_url"]] for row in gallery]
    truth = np.array([bool(row["concepts"]) for row in gallery])
    require(truth.sum() >= 2 and (~truth).sum() >= 2, "Use both documented tournament and control captures")
    in_window = np.array([START <= row["captured"] <= END for row in metadata])
    calendar = in_window.astype(float)
    schedule_join = np.array([(row["captured"], row["venue"]) in day_venues for row in metadata], dtype=float)
    other_matches = np.array([row.get("control_id") == "2025-concacaf-gold-cup" for row in metadata])
    require(other_matches.sum() >= 2 and np.all(in_window[other_matches]), "Keep two same-window matches from the other tournament")
    pool = np.stack([images[row["id"]] for row in gallery])
    (memory,) = support_bank(design, images).values()
    (query,) = design["queries"]
    prompts = query["model_text"]
    routed, _ = route_query(prompts["requested"], (memory,))
    require(len(routed) == 1 and routed[0] is memory and len(memory.support) == 5,
            "Route the exact event name to its five fixture references")
    name = language[prompts["requested"]]
    _, method, weight, beta = FIXED_NAME_BLEND
    requested = pool @ name
    hybrid = score_catalog(pool, name, (memory.support,), method, weight, beta)
    scores = {
        "random_expected": np.zeros(len(gallery)),
        "real_name_text": requested,
        "coarse_text": pool @ language[prompts["coarse"]],
        "visual_description": pool @ language[prompts["detailed"]],
        "five_shot_centroid": score_catalog(pool, name, (memory.support,), "centroid"),
        "five_shot_name_blend": hybrid,
        "calendar_only": calendar,
        "calendar_then_name": 4. * calendar + requested,
        "calendar_then_blend": 4. * calendar + hybrid,
        "date_and_venue_fixture_join": schedule_join,
        "fixture_join_then_name": 4. * schedule_join + requested,
        "fixture_join_then_blend": 4. * schedule_join + hybrid,
    }
    results = {}
    for policy, values in scores.items():
        differences = values[truth, None] - values[None, other_matches]
        results[policy] = {"average_precision": expected_ap(values, truth),
                           "same_window_match_pair_accuracy": float(np.mean((np.sign(differences) + 1.) / 2.)),
                           "scores": {row["id"]: float(value) for row, value in zip(gallery, values, strict=True)}}
    shot_curve = {}
    for count in (1, 2, 3, 5):
        samples = []
        for indices in combinations(range(len(memory.support)), count):
            reference = memory.support[list(indices)]
            values = score_catalog(pool, name, (reference,), method, weight, beta)
            samples.append(expected_ap(values, truth))
        shot_curve[str(count)] = {"mean_ap": float(np.mean(samples)), "min_ap": min(samples), "max_ap": max(samples),
                                 "subsets": len(samples)}
    return {"policies": results, "fixed_blend_shot_curve": shot_curve}


def main():
    design = json.loads(MANIFEST.read_bytes())
    selection = json.loads(SELECTION.read_bytes())
    schedule = json.loads(FIXTURES.read_bytes())
    fingerprint = digest(design)
    require(design["analysis_track"] == TRACK and fingerprint == EXPECTED_DESIGN_SHA256, "Use the frozen Club World Cup design")
    require(design["source_selection_sha256"] == digest(selection) and design["fixture_schedule_sha256"] == digest(schedule),
            "Event provenance or official fixture data changed after the design freeze")
    validate_selection(selection, schedule)
    provenance = json.loads(CHECKPOINT_PROVENANCE.read_bytes())["models"]
    prompts = tuple(dict.fromkeys(design["queries"][0]["model_text"].values()))
    output = {"design_sha256": fingerprint, "fixture_schedule_sha256": digest(schedule), "track": TRACK,
              "label_source": "documented match and capture provenance", "models": {}}
    for checkpoint in CHECKPOINTS:
        model, processor, _ = load_model_and_processor(checkpoint, local_files_only=True)
        space = embedding_space(checkpoint)
        verify_checkpoint_provenance(checkpoint, space["weights_revision"], design["checkpoint_cutoff"], provenance[checkpoint])
        images = asset_features(design, MEDIA, model, processor)
        language = dict(zip(prompts, encode_texts(model, processor, prompts).cpu().numpy(), strict=True))
        output["models"][checkpoint] = {"space": space, **evaluate(design, selection, schedule, images, language)}
        del model
    write_prepared_record(OUTPUT, canonical_json(output))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
