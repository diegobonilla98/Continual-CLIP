import hashlib
import json
import shutil
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import requests

from research.build_named_product_review import stage_roles, write_prepared_record
from research.cohort_review import canonical_json, digest, file_sha256, finish_packet, prepare
from research.prepare_product_inbox import OUT as PRODUCT_INBOX, REQUEST_SECONDS, load_bytes
from research.scan_product_candidates import CUTOFF, USER_AGENT
from research.validate_cohort import MIN_MATCHED_CONTROL_GROUPS, PRIMARY_QUERY_KIND, require


ADMIN = Path("data/architecture_grand_ring")
SOURCE = Path("D:/hf/prospective_expo_screen")
MEDIA = Path("D:/hf/architecture_grand_ring_media")
REVIEW = Path("D:/hf/architecture_grand_ring_review")
MODE = "prepare"
TRACK = "completed_structure_photographic_generalization"
CONCEPT_ID = "osaka-expo-2025-grand-ring"
NAME = "Grand Ring at Expo 2025 Osaka"
OPENED = "2025-04-13"
SCOPE = ("The actual completed Grand Ring at Expo 2025 Osaka in a photograph where its timber frame, roof or circular "
         "outline is identifiable. A pavilion on the same site is relevant only if the completed Ring is visibly identifiable "
         "in the frame. Exclude renders, replicas and unrelated wooden structures. Grade weak partial visibility as ambiguous.")
PROMPT = f"a photograph of the {NAME}"


def stage_originals(selection):
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for row in selection:
            path = SOURCE / row["path"]
            require(path.resolve().is_relative_to(SOURCE.resolve()), f"Invalid source path for {row['id']}")
            if not path.exists():
                alternate = PRODUCT_INBOX / row["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                if alternate.is_file():
                    require(file_sha256(alternate) == row["sha256"], f"Candidate bytes changed: {row['id']}")
                    shutil.copyfile(alternate, path)
                else:
                    content = load_bytes(session, row["asset_url"])
                    require(hashlib.sha256(content).hexdigest() == row["sha256"], f"Candidate bytes changed: {row['id']}")
                    write_prepared_record(path, content)
                    time.sleep(REQUEST_SECONDS)
            require(file_sha256(path) == row["sha256"], f"Candidate bytes changed: {row['id']}")


def build_design(selection):
    plan = {"support": [], "gallery": []}
    groups = defaultdict(set)
    for row in selection:
        control = row.get("control_id")
        role = row["role"]
        group = row["group"]
        captured = row["captured"]
        require(date.fromisoformat(captured) >= date.fromisoformat(OPENED), "A capture predates public opening")
        require(group == f"expo-osaka-{captured}", "Group every pavilion capture from the same Expo day")
        require(role in plan and (not control or role == "gallery"), "Source role or matched control is invalid")
        plan[role].append({**row, "concepts": [] if control else [CONCEPT_ID], "partition": "test"})
        groups["control" if control else role].add(group)
    require(len(plan["support"]) == len(groups["support"]) == 5, "Use exactly five enrollment photos on separate days")
    require(not groups["support"] & (groups["gallery"] | groups["control"]), "Expo capture days cross roles")
    require(len(groups["gallery"] & groups["control"]) >= MIN_MATCHED_CONTROL_GROUPS,
            "Matched gallery captures need positives and controls photographed on at least two shared days")
    roles = stage_roles(plan, SOURCE, MEDIA)
    concept = {"id": CONCEPT_ID, "name": NAME, "partition": "test", "family": "event landmark",
               "first_available": OPENED, "date_basis": "Public access to the completed structure",
               "evidence_url": "https://www.expo2025.or.jp/en/news/news-20250225-07/",
               "completion_evidence_url": "https://www.expo2025.or.jp/en/news/news-20250228-04/",
               "prior_render_documented": "2022-07-13",
               "prior_render_url": "https://www.expo2025.or.jp/en/news/news-20220713-01/",
               "scope": SCOPE, "referent_unit": "one physical structure",
               "matched_control_ids": sorted(row["control_id"] for row in plan["gallery"] if row.get("control_id"))}
    query = {"id": f"{CONCEPT_ID}-known-name", "kind": PRIMARY_QUERY_KIND, "partition": "test", "concepts": [CONCEPT_ID],
             "text": f"Find a photograph of the {NAME}. {SCOPE}",
             "model_text": {"requested": PROMPT, "coarse": "a photograph of a large wooden structure at an exposition",
                            "detailed": "a photograph of a continuous circular timber roof with stacked horizontal beams and tall repeating lattice columns"},
             "candidates": sorted(row["id"] for row in roles["gallery"])}
    return {"schema": 2, "study_stage": "heldout_review", "analysis_track": TRACK, "checkpoint_cutoff": CUTOFF.isoformat(),
            "source_selection_sha256": digest(selection), "concepts": [concept], "queries": [query], **roles}


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        require(design["analysis_track"] == TRACK, "Use the completed-structure review design")
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_architecture.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    selection = json.loads((ADMIN / "source_selection.json").read_bytes())
    stage_originals(selection)
    design = build_design(selection)
    write_prepared_record(ADMIN / "design.json", canonical_json(design))
    report = prepare(design, MEDIA, REVIEW, ADMIN / "credits.json")
    print(json.dumps({"track": TRACK, "supports": len(design["support"]), **report}, indent=2))


if __name__ == "__main__":
    main()
