import copy
import json
from pathlib import Path

from research.build_named_product_review import ADMIN as DEVELOPMENT_ADMIN, stage_roles, write_prepared_record
from research.cohort_review import canonical_json, digest, finish_packet, prepare
from research.cohort_sources import MINIMUM, plan_sources
from research.prepare_heldout_products import CATALOG, OUTPUT as ORIGINAL_MEDIA
from research.scan_product_candidates import CUTOFF
from research.validate_cohort import PRIMARY_QUERY_KIND, require


ADMIN = Path("data/prospective_heldout")
MEDIA = Path("D:/hf/prospective_heldout_media")
REVIEW = Path("D:/hf/prospective_heldout_review")
MODE = "prepare"
PROMPTS = {
    "bmw-ix3-na5": (
        "an exterior photo of a BMW iX3 (NA5) with the standard wheelbase",
        "an exterior photo of a BMW electric SUV with the standard wheelbase",
        "an exterior photo of the standard-wheelbase BMW electric SUV with narrow upright paired grilles, dark horizontal headlamp panels, and slim segmented rear lights",
    ),
    "mercedes-cla-c174": (
        "an exterior photo of a Mercedes-Benz CLA (C174) electric sedan",
        "an exterior photo of a Mercedes-Benz electric sedan",
        "an exterior photo of a low four-door Mercedes-Benz electric sedan with an arched roof, a closed patterned front with star motifs, and a horizontal rear light strip",
    ),
    "suzuki-e-vitara": (
        "an exterior photo of a Suzuki e Vitara",
        "an exterior photo of a Suzuki compact electric SUV",
        "an exterior photo of a Suzuki compact electric SUV with angular split lamps, a narrow dark front panel, heavy wheel arch cladding and hidden rear door handles",
    ),
    "nissan-leaf-ze2": (
        "an exterior photo of a Nissan Leaf (third generation), model code ZE2",
        "an exterior photo of a Nissan electric crossover",
        "an exterior photo of a compact Nissan electric crossover with a sloping coupe-like roof, flush front door handles, a slim connected front light strip and a black rear light panel",
    ),
}


def rebuild_source_plan(inventory, screened, planned, development, source, prompts):
    ballot = copy.deepcopy(screened)
    for identifier in planned["selection"]["excluded_shared_event_assets"]:
        item = inventory["assets"][identifier]
        subject = inventory["targets"][item["category"]]["id"]
        del ballot["judgments"][subject][identifier]
        del ballot["provenance"][identifier]
    selected = {key: "test" for key in planned["allocated_groups_by_identity"]}
    rebuilt = plan_sources(inventory, ballot, selected, source, development)
    for field, value in rebuilt.items():
        require(value == planned[field], f"Held-out allocation changed in {field}. Review the source proposal before producing a packet.")
    require(not rebuilt["shortfall"] and not rebuilt["matched_control_shortfall"], "The proposed wave lacks sufficient capture groups")
    require(set(selected) == set(prompts), "Freeze queries for every target in the proposed held-out wave")
    return rebuilt


def make_design(inventory, plan, source, media, prompts):
    roles = stage_roles(plan, source, media)
    gallery = sorted(row["id"] for row in roles["gallery"])
    concepts, queries = [], []
    for name, scope in inventory["targets"].items():
        key = scope["id"]
        if key not in prompts:
            continue
        requested, coarse, detailed = prompts[key]
        concepts.append({"id": key, "name": name, "family": scope["family"], "partition": "test",
                         "first_available": scope["date"], "evidence_url": scope["evidence_url"], "scope": scope["scope"],
                         "public_disclosure": scope.get("reveal_date", scope["date"]),
                         "disclosure_url": scope.get("reveal_evidence_url", scope["evidence_url"]),
                         "matched_control_ids": scope["matched_control_ids"]})
        queries.append({"id": f"{key}-known-name", "kind": PRIMARY_QUERY_KIND, "partition": "test", "concepts": [key],
                        "text": requested[0].upper() + requested[1:] + ".",
                        "model_text": {"requested": requested, "coarse": coarse, "detailed": detailed}, "candidates": gallery})
    return {"schema": 2, "study_stage": "heldout_review", "checkpoint_cutoff": CUTOFF.isoformat(),
            "source_allocation_sha256": digest(plan), "concepts": concepts, "queries": queries, **roles}


def run_wave(mode, admin, media, review, catalog, original_media, prompts, reviewed_name):
    if mode == "merge":
        designed = json.loads((admin/"design.json").read_bytes())
        require(designed["study_stage"] == "heldout_review", "This packet collects held-out wave judgments")
        finish_packet(designed, review, admin/"credits.json", admin/reviewed_name)
        return
    require(mode == "prepare", "Choose prepare or merge")
    inventory = json.loads(catalog.read_bytes())
    screened = json.loads((admin/"technical_screening_proposal.json").read_bytes())
    planned = json.loads((admin/"provisional_allocation.json").read_bytes())
    development = json.loads((DEVELOPMENT_ADMIN/"design.json").read_bytes())
    plan = rebuild_source_plan(inventory, screened, planned, development, original_media, prompts)
    design = make_design(inventory, plan, original_media, media, prompts)
    write_prepared_record(admin/"design.json", canonical_json(design))
    report = prepare(design, media, review, admin/"credits.json")
    print(json.dumps({"stage": design["study_stage"], "supports": len(design["support"]), **report}, indent=2))


def main():
    run_wave(MODE, ADMIN, MEDIA, REVIEW, CATALOG, ORIGINAL_MEDIA, PROMPTS, "reviewed_vehicles.json")


if __name__ == "__main__":
    main()
