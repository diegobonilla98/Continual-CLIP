import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, embedding_space, encode_texts, load_model_and_processor
from research.benchmark_prospective import FIXED_NAME_BLEND, asset_features, relevance_metrics, support_bank
from research.bundle_prospective_review import wave_paths
from research.cohort_review import canonical_json, digest
from research.validate_cohort import require, validate
from retrieval import route_query, score_catalog


MANIFEST, MEDIA = wave_paths(("event_paris_cauldron",))[0]
TRACK = "event_configuration_photographic_generalization"
EXPECTED_MANIFEST_SHA256 = ""
OUTPUT = Path(__file__).with_name("paris_cauldron_results.json")
POLICIES = {
    "real_name_text": ("requested", "base", 0., 5.5),
    "coarse_text": ("coarse", "base", 0., 5.5),
    "visual_description": ("detailed", "base", 0., 5.5),
    "support_centroid": ("requested", "centroid", 1., 5.5),
    "real_name_and_support": FIXED_NAME_BLEND,
}


def pair_results(air_scores, ground_scores, pairs):
    result = {}
    for group, (air, ground) in pairs.items():
        air_margin = float(air_scores[air] - air_scores[ground])
        ground_margin = float(ground_scores[ground] - ground_scores[air])
        result[group] = {"airborne_margin": air_margin, "grounded_margin": ground_margin,
                         "orders_both_states_correctly": air_margin > 0 and ground_margin > 0,
                         "contrast": air_margin + ground_margin}
    return result


def evaluate(manifest, images, language):
    assets = sorted(manifest["gallery"], key=lambda row: row["id"])
    vectors = np.stack([images[row["id"]] for row in assets])
    bank = tuple(support_bank(manifest, images).values())
    require(len(bank) == 1, "The event-state pilot uses one enrolled installation")
    queries = {row.get("visual_state", "unqualified"): row for row in manifest["queries"]}
    require(set(queries) == {"unqualified", "airborne", "grounded"} and len(manifest["queries"]) == 3,
            "The event study requires the same named installation in all three query conditions")
    grades = {state: np.array([row["relevance"][photo["id"]] for photo in assets]) for state, row in queries.items()}
    candidates = {group: {} for group in manifest["matched_state_groups"]}
    for index, row in enumerate(assets):
        if row["group"] in candidates and row["concepts"]:
            candidates[row["group"]][row["visual_state"]] = index
    pairs = {}
    for group, candidate in candidates.items():
        air, ground = candidate["airborne"], candidate["grounded"]
        if (grades["airborne"][air] >= 2 > grades["airborne"][ground]
                and grades["grounded"][ground] >= 2 > grades["grounded"][air]
                and min(grades["unqualified"][[air, ground]]) >= 2):
            pairs[group] = air, ground
    routes = {state: route_query(row["model_text"]["requested"], bank)[0] for state, row in queries.items()}
    require(all(tuple(c.name for c in routed) == (bank[0].name,) for routed in routes.values()),
            "All three study queries need the same exact-name route")
    results = {}
    for label, (view, method, weight, beta) in POLICIES.items():
        scores = {state: score_catalog(vectors, language[row["model_text"][view]], tuple(c.support for c in routes[state]),
                                       method, weight, beta) for state, row in queries.items()}
        results[label] = {"retrieval": {state: relevance_metrics(scores[state], grades[state]) for state in queries},
                          "pairs": pair_results(scores["airborne"], scores["grounded"], pairs)}
    base = results["real_name_text"]["pairs"]
    blend = results["real_name_and_support"]["pairs"]
    errors = {group: abs(blend[group]["contrast"] - base[group]["contrast"]) for group in pairs}
    require(all(error <= 1e-6 for error in errors.values()), "Fixed memory should cancel from the difference of query margins")
    return {"policies": results, "usable_outings": sorted(pairs), "excluded_outings": sorted(candidates.keys() - pairs.keys()),
            "additive_contrast_error": errors}


def main():
    require(MANIFEST.is_file(), "Independent cauldron relevance judgments must be locked before encoding these photos")
    manifest = json.loads(MANIFEST.read_bytes())
    require(manifest.get("analysis_track") == TRACK and manifest.get("study_stage") == "heldout_review",
            "Use a locked event-configuration manifest")
    validate(manifest)
    checksum = digest(manifest)
    require(checksum == EXPECTED_MANIFEST_SHA256, "Set the locked event manifest SHA-256 before scoring")
    prompts = sorted({value for row in manifest["queries"] for value in row["model_text"].values()})
    results = {"manifest_sha256": checksum, "shots": 5, "track": TRACK, "models": {}}
    for checkpoint in CHECKPOINTS:
        model, processor, _ = load_model_and_processor(checkpoint)
        images = asset_features(manifest, MEDIA, model, processor)
        language = dict(zip(prompts, encode_texts(model, processor, prompts).cpu().numpy()))
        results["models"][checkpoint] = {"space": embedding_space(checkpoint), **evaluate(manifest, images, language)}
        del model
    OUTPUT.write_bytes(canonical_json(results))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
