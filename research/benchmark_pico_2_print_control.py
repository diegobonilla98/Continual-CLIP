import json
from pathlib import Path

from encoder_utils import CHECKPOINTS, encode_texts, load_model_and_processor
from research.benchmark_prospective import MEDIA_ROOT, OUTPUT as PRIMARY_RESULTS, TEXT_BASELINES, CONTROLS, PRIMARY_MEMORY
from research.benchmark_prospective import asset_features, case_metrics, cases, support_bank, verify_checkpoint_provenance
from research.build_named_product_review import write_prepared_record
from research.cohort_review import canonical_json, digest
from research.prepare_pico_2_print_control import DESIGN, OUTPUT as DERIVATIVES, REGIONS
from research.validate_cohort import MANIFEST_PATH, require, validate


IDENTITY = "raspberry-pi-pico-2"
OUTPUT = Path(__file__).with_name("pico_2_print_control_results.json")
VIEW_PAIRS = {
    "original": ("original", "original"),
    "gallery_mark": ("original", "generation_print_masked"),
    "gallery_sham": ("original", "sham_masked"),
    "support_mark": ("generation_print_masked", "original"),
    "support_sham": ("sham_masked", "original"),
    "both_mark": ("generation_print_masked", "generation_print_masked"),
    "both_sham": ("sham_masked", "sham_masked"),
}


def frozen_case(manifest, design, receipt, specification, primary):
    require(manifest["schema"] == 2 and manifest.get("study_stage") == "prospective", "Use the locked prospective study")
    validate(manifest)
    require(primary["manifest_sha256"] == digest(manifest), "Score the locked primary benchmark before the print diagnostic")
    require(receipt["design_sha256"] == specification["design_sha256"] == digest(design)
            and receipt["regions_sha256"] == digest(specification), "The print diagnostic inputs changed")
    subset = {}
    for role in ("support", "gallery", "concepts", "queries"):
        proposed = {row["id"]: row for row in design[role]}
        subset[role] = [row for row in manifest[role] if row["id"] in proposed]
        require({row["id"] for row in subset[role]} == proposed.keys(), f"The locked study lacks the Pico 2 {role}")
        if role in ("support", "gallery"):
            require(all(row["sha256"] == proposed[row["id"]]["sha256"] == receipt["photos"][row["id"]]["source_sha256"]
                        for row in subset[role]), f"The locked Pico 2 {role} photos changed")
    require([row["id"] for row in subset["concepts"]] == [IDENTITY] and len(subset["queries"]) == 1,
            "The print diagnostic requires the original Pico 2 single-identity query")
    query = subset["queries"][0]
    original_query = design["queries"][0]
    require(query["model_text"] == original_query["model_text"] and set(query["relevance"]) == set(original_query["candidates"]),
            "The locked Pico 2 prompt or gallery pool changed")
    return subset


def score_views(subset, vectors, language, memory):
    require(memory in PRIMARY_MEMORY, "Use the registered development-selected blend")
    policies = {"zero_shot": TEXT_BASELINES[0], "centroid": CONTROLS[1], "selected_blend": memory}
    results = {}
    for name, (support_view, gallery_view) in VIEW_PAIRS.items():
        features = {row["id"]: vectors[view][row["id"]] for role, view in (("support", support_view), ("gallery", gallery_view))
                    for row in subset[role]}
        row, = cases(subset, "test", support_bank(subset, features), features, language)
        require(row["actual"] == (IDENTITY,) and len(row["support"][0]) == 5, "The original five references must be routed")
        results[name] = {method: case_metrics(row, policy, row["support"]) for method, policy in policies.items()}
    effects = {side: {method: results[f"{side}_mark"][method]["ap"] - results[f"{side}_sham"][method]["ap"]
                     for method in policies} for side in ("gallery", "support", "both")}
    return {"policies": policies, "metrics": results, "mark_minus_sham_ap": effects}


def main():
    require(MANIFEST_PATH.is_file() and PRIMARY_RESULTS.is_file(),
            "The locked prospective manifest and primary retrieval results are required before the print diagnostic")
    manifest = json.loads(MANIFEST_PATH.read_bytes())
    primary = json.loads(PRIMARY_RESULTS.read_bytes())
    design = json.loads(DESIGN.read_bytes())
    specification = json.loads(REGIONS.read_bytes())
    derivatives = DERIVATIVES / digest(specification)
    receipt = json.loads((derivatives / "receipt.json").read_bytes())
    subset = frozen_case(manifest, design, receipt, specification, primary)
    prompts = list(dict.fromkeys(subset["queries"][0]["model_text"].values()))
    result = {"manifest_sha256": digest(manifest), "primary_results_sha256": digest(primary),
              "regions_sha256": digest(specification), "derivatives_sha256": digest(receipt),
              "relevance": subset["queries"][0]["relevance"], "view_pairs": VIEW_PAIRS, "models": {}}
    for name in CHECKPOINTS:
        primary_model = primary["models"][name]
        original_result = primary_model["scores"]
        memory = tuple(original_result["selected"]["memory"])
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        verify_checkpoint_provenance(name, model.retrieval_space["weights_revision"], manifest["checkpoint_cutoff"],
                                     primary_model["weight_provenance"])
        vectors = {"original": asset_features(subset, MEDIA_ROOT, model, processor)}
        for variant in ("generation_print_masked", "sham_masked"):
            modified = {role: [{**row, **receipt["photos"][row["id"]]["views"][variant]} for row in subset[role]]
                        for role in ("support", "gallery")}
            vectors[variant] = asset_features(modified, derivatives, model, processor)
        language = dict(zip(prompts, encode_texts(model, processor, prompts).cpu().numpy(), strict=True))
        measured = score_views(subset, vectors, language, memory)
        query_id = subset["queries"][0]["id"]
        previous, = (row["scores"] for row in original_result["evaluation"]["test"]["per_query"] if row["id"] == query_id)
        for variant, baseline in (("zero_shot", "requested_text"), ("centroid", "centroid"), ("selected_blend", "memory")):
            require(measured["metrics"]["original"][variant] == previous[baseline],
                    f"The original Pico 2 scores must reproduce the primary run for {name} and {variant}")
        result["models"][name] = measured
        del model
    write_prepared_record(OUTPUT, canonical_json(result))


if __name__ == "__main__":
    main()
