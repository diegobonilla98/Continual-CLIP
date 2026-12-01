import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, embedding_space, encode_texts, load_model_and_processor
from research.benchmark_prospective import FIXED_NAME_BLEND, asset_features, support_bank
from research.build_artemis_mission_study import END, MANIFEST, MEDIA, SELECTION, START, TRACK
from research.build_named_product_review import write_prepared_record
from research.cohort_review import canonical_json, digest
from research.validate_cohort import require
from retrieval import route_query, score_catalog


EXPECTED_DESIGN_SHA256 = "b7afff17edcc4531d6d74e75c784d09ee50dc65ed7d30e1aa6b985e5b7c22bd1"
OUTPUT = Path(__file__).with_name("artemis_mission_results.json")


def expected_ap(scores, truth):
    contribution = 0.
    earlier_size = earlier_hits = 0
    for value in sorted(set(scores), reverse=True):
        block = truth[scores == value]
        size, hits = len(block), int(block.sum())
        if hits:
            preceding = np.arange(size)
            other_hits = (hits - 1) / max(size - 1, 1)
            contribution += (hits / size) * ((earlier_hits + 1 + preceding * other_hits) /
                                            (earlier_size + preceding + 1)).sum()
        earlier_size += size
        earlier_hits += hits
    return float(contribution / earlier_hits)


def score_summary(scores, truth, rows, pairs):
    margins = scores[[target for target, _ in pairs]] - scores[[control for _, control in pairs]]
    return {"average_precision": expected_ap(scores, truth),
            "phase_pair_accuracy": float(np.mean((np.sign(margins) + 1) / 2)),
            "pairs": [{"target": rows[target]["id"], "control": rows[control]["id"], "margin": float(margin)}
                      for (target, control), margin in zip(pairs, margins)]}


def evaluate(design, selection, images, language):
    selected = {(row["group"], row["source_url"]): row for row in selection}
    require(len(selected) == len(selection), "Event evidence must uniquely identify its capture and source")
    rows = sorted(design["gallery"], key=lambda row: row["id"])
    metadata = [selected[row["group"], row["source_url"]] for row in rows]
    truth = np.array([bool(row["concepts"]) for row in rows])
    phases = [row["phase"] for row in metadata]
    pairs = [(i, j) for i in np.flatnonzero(truth) for j in np.flatnonzero(~truth) if phases[i] == phases[j]]
    require({i for i, _ in pairs} == set(np.flatnonzero(truth)) and {j for _, j in pairs} == set(np.flatnonzero(~truth)),
            "Every gallery image needs a same-phase target or control")
    require(all(row["captured"] for row in metadata), "Use exact capture dates for the event gallery")
    within_window = np.array([START <= row["captured"] <= END for row in metadata], dtype=float)
    raw = np.stack([images[row["id"]] for row in rows])
    memory, = support_bank(design, images).values()
    require(len(memory.support) == 5, "The fixed event policy uses five capture groups")
    prompts = design["queries"][0]["model_text"]
    routed, _ = route_query(prompts["requested"], (memory,))
    require(len(routed) == 1 and routed[0] is memory, "The event query must resolve the enrolled exact name")
    name = language[prompts["requested"]]
    _, method, weight, beta = FIXED_NAME_BLEND
    hybrid = score_catalog(raw, name, (memory.support,), method, weight, beta)
    one_shot = [score_catalog(raw, name, (reference[None, :],), method, weight, beta) for reference in memory.support]
    scores = {"real_name_text": raw @ name, "coarse_text": raw @ language[prompts["coarse"]],
              "visual_description": raw @ language[prompts["detailed"]],
              "five_shot_centroid": score_catalog(raw, name, (memory.support,), "centroid"),
              "five_shot_name_blend": hybrid, "capture_date_window": within_window}
    date_priority = 4. * within_window
    for policy in ("real_name_text", "coarse_text", "visual_description", "five_shot_centroid", "five_shot_name_blend"):
        scores[f"capture_date_then_{policy}"] = date_priority + scores[policy]
    results = {key: score_summary(score, truth, rows, pairs) for key, score in scores.items()}
    single_ap = [expected_ap(score, truth) for score in one_shot]
    results["one_shot_name_blend"] = {"average_precision": float(np.mean(single_ap)), "per_reference_ap": single_ap}
    return results


def main():
    design = json.loads(MANIFEST.read_bytes())
    selection = json.loads(SELECTION.read_bytes())
    fingerprint = digest(design)
    require(design["analysis_track"] == TRACK and fingerprint == EXPECTED_DESIGN_SHA256, "Use the frozen event design")
    require(design["source_selection_sha256"] == digest(selection), "Event source selection changed")
    prompts = tuple(design["queries"][0]["model_text"].values())
    output = {"design_sha256": fingerprint, "track": TRACK, "label_source": "official capture provenance", "models": {}}
    for checkpoint in CHECKPOINTS:
        model, processor, _ = load_model_and_processor(checkpoint)
        images = asset_features(design, MEDIA, model, processor)
        language = dict(zip(prompts, encode_texts(model, processor, prompts).cpu().numpy()))
        output["models"][checkpoint] = {"space": embedding_space(checkpoint), "policies": evaluate(design, selection, images, language)}
        del model
    write_prepared_record(OUTPUT, canonical_json(output))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
