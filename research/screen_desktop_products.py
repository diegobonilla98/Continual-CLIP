import json
from collections import defaultdict
from pathlib import Path

from research.build_desktop_review import ADMIN, PROMPTS
from research.build_named_product_review import ADMIN as DEVELOPMENT_ADMIN, write_prepared_record
from research.build_product_inbox_board import screening_digest
from research.cohort_review import canonical_json
from research.cohort_sources import MINIMUM, plan_sources
from research.prepare_desktop_products import CATALOG, OUTPUT
from research.validate_cohort import require


SCREENED_CAPTURES = {
    "File:Mac mini 2024.jpg": ("seasider-mac-mini-maine-20241109", "Original full frame with front ports. Associated crop and edit remain in this capture."),
    "File:M4 Mac mini.jpg": ("kyu3-apple-nagoya-sakae-20241117", "Own-work frame at Apple Nagoya Sakae. Matching bottom and power-button views identify the same session."),
    "File:M4 Mac mini - 1.jpg": ("kyu3-nagoya-electronics-20250329", "March capture at an electronics retailer in Nagoya. A companion image shows the same unit alongside a Mac Studio."),
    "File:MacMiniM4.jpg": ("chiru-east-bay-mac-mini-20250215", "Original compact chassis on carpet in the San Francisco East Bay, restricted to the gallery as a non-retail test."),
    "File:Mac mini (M4, 2024) - Backside.jpg": ("azuresaturn-mac-mini-20251225", "Rear chassis with three Thunderbolt ports at a plain wall and dark shelf. Different date and setting from the preserved December 23 retail laptop capture."),
    "File:Mac mini M4 2024-11-16 1.jpg": ("yelderberry-san-mateo-20241116", "November retail unit on wood. Source geotag is in San Mateo."),
    "File:Mac mini M4 2024-12-19 1.jpg": ("yelderberry-san-jose-20241219", "December unit with rear ports and store security holder on a white surface. The source geotag is in San Jose, separate from San Mateo."),
    "File:Mac Mini (2018).jpg": ("derorgmas-mac-mini-20191004", "Own-work older dark, low-profile Mac mini. The front face has no ports."),
    "File:Mac mini 2018.jpg": ("khaosaming-mac-mini-20200512", "Older Mac mini shot on a gridded mat. Source also records the matching power-lead view."),
    "File:Mac mini (2018) + 64GB Memory (50333782751).jpg": ("ohkubo-mac-mini-20200830", "Original older intact Mac mini with memory packaging partly covering its top. Related teardown photos are excluded."),
    "File:Mac Studio (2022) front.jpg": ("yasu-mac-studio-20220330", "Mac Studio front on a plain background. Front card slot distinguishes the similar case."),
    "File:Mac Studio - 1.jpg": ("kkpcw-mac-studio-20220416", "Original Mac Studio photographed at a retail table. Same creator alias as Kyu3 with an earlier product and distinct session."),
    "File:Mac Studio with Studio Display, Magic Keyboard, and Magic Trackpad in Apple Store.jpg": ("dancingpolishcow-mac-studio-20220522", "Apple Store Mac Studio and companion display. Visible front card slot and taller chassis."),
    "File:Back of a Mac Studio.jpg": ("hudson-mac-studio-20230816", "Original Flickr back view of the taller Mac Studio with the rear ventilation grille."),
}


def main():
    inventory = json.loads(CATALOG.read_bytes())
    by_title = {row["commons_title"]: (key, row) for key, row in inventory["assets"].items()}
    require(len(by_title) == len(inventory["assets"]), "The desktop catalog contains repeated file titles")
    judgments, provenance = defaultdict(dict), {}
    for title, (group, evidence) in SCREENED_CAPTURES.items():
        identifier, asset = by_title[title]
        subject = inventory["targets"][asset["category"]]["id"]
        judgments[subject][identifier] = 3
        provenance[identifier] = {"group": group, "captured": asset["declared_capture"], "evidence": evidence}
    screened = {"schema": 1, "design_sha256": screening_digest(inventory), "reviewer": "technical-source-screening",
                "judgments": judgments, "provenance": provenance}
    development = json.loads((DEVELOPMENT_ADMIN / "design.json").read_bytes())
    plan = plan_sources(inventory, screened, dict.fromkeys(PROMPTS, "test"), OUTPUT, development)
    require(not plan["shortfall"] and not plan["matched_control_shortfall"], "Insufficient 2024 Mac mini captures or matched controls")
    earlier = [json.loads(path.read_bytes()) for path in Path("data").glob("prospective_*/design.json") if path.parent != ADMIN]
    groups = {row["group"] for design in earlier for role in MINIMUM for row in design[role]}
    hashes = {row["original_sha256"] for design in earlier for role in MINIMUM for row in design[role]}
    require(not groups & {row["group"] for row in provenance.values()}, "An earlier wave uses a proposed desktop group")
    require(not hashes & {inventory["assets"][key]["sha256"] for key in provenance}, "An earlier wave uses a proposed desktop image")
    plan["selection"] = {"source": "technical_screening_proposal.json", "excluded_shared_event_assets": {},
                         "scope": "Exact 2024 enclosure, intact older Mac mini and Mac Studio controls. Provisional source screen, independent relevance grades pending."}
    ADMIN.mkdir(parents=True, exist_ok=True)
    write_prepared_record(ADMIN / "technical_screening_proposal.json", canonical_json(screened))
    write_prepared_record(ADMIN / "provisional_allocation.json", canonical_json(plan))
    print(json.dumps({key: plan[key] for key in ("allocated_groups_by_identity", "matched_control_groups_by_identity")}, indent=2))


if __name__ == "__main__":
    main()
