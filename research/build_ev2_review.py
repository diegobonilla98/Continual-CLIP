import json
from collections import defaultdict
from pathlib import Path

from research.build_heldout_product_review import run_wave
from research.build_named_product_review import ADMIN as DEVELOPMENT_ADMIN, write_prepared_record
from research.build_product_inbox_board import screening_digest
from research.cohort_review import canonical_json
from research.cohort_sources import MINIMUM, plan_sources
from research.prepare_ev2_review import CATALOG, GALLERY_ONLY, OUTPUT
from research.validate_cohort import require


ADMIN = Path("data/prospective_ev2")
MEDIA = Path("D:/hf/prospective_ev2_media")
REVIEW = Path("D:/hf/prospective_ev2_review")
MODE = "prepare"
PROMPTS = {
    "kia-ev2": (
        "an exterior photo of a production Kia EV2",
        "an exterior photo of a small Kia electric crossover",
        "an exterior photo of a short upright Kia electric crossover with vertical headlights at the front corners, small separate vertical lights just inboard of them, and angular outer rear lamps set low beside a wide black tailgate panel",
    ),
}
SCREENED = {
    "File:Kia EV2 front Poznań Motor Show 2026.jpg": (
        "poznan-motor-show-2026",
        "Production light-blue car with dark wheels and base-trim front bumper at the Poznań Motor Show. The companion rear view shares the capture.",
    ),
    "File:Terminal 3, Frankfurt (20260517-P1075388).jpg": (
        "frankfurt-terminal-3-20260517",
        "Photo of the physical production exterior from the front at Terminal 3. The adjacent side image shows the same display unit. The vehicle on the screen behind it is excluded as a separate capture.",
    ),
    "File:Kia EV2 - 21 June 2026.jpg": (
        "aethonatic-ev2-20260621",
        "Outdoor street display of the dark production exterior at the Love Loughborough Car Show. Distinct setting and visibly different body color from the other selected captures.",
    ),
    "File:Kia EV2 IMG 6849.jpg": (
        "automobil-messe-bietigheim-20260613",
        "Production car at Automobil Messe Bietigheim, with a dealer plaque and a clear front quarter. Omit the similarly colored Ditzingen dealer photograph while physical separation is unresolved.",
    ),
    "File:Kia EV2 IMG 7806.jpg": (
        "migl-ludwigsburg-20260809",
        "Uncropped red production exterior with a visible front fascia in Ludwigsburg. The September photo from the same creator shows a different body color.",
    ),
    "File:Kia EV2 IMG 8438.jpg": (
        "migl-ludwigsburg-20260906",
        "Uncropped light-gray production exterior at a separate Ludwigsburg capture. The distinct paint and capture date separate it from the August red car.",
    ),
    "File:Kia EV2 - Avant.jpg": (
        "paris-motor-show-2026",
        "Original light-colored production exterior at the 2026 Paris Motor Show. The rear view shares the photographer and stand.",
    ),
    "File:Kia EV3 during 2025 Wikitambang.jpg": (
        "wikitambang-kia-ev3-20250207",
        "Production EV3 with the older, larger body and first-generation EV3 fascia, photographed outdoors in a separate outing.",
    ),
    "File:Kia EV3 Earth – f 21042025.jpg": (
        "m93-kia-ev3-earth-20250421",
        "Light-blue EV3 with a front-quarter view and factory body. The source date and separate vehicle distinguish it from the 2026 light-blue EV2 captures.",
    ),
    "File:Kia EV3 DSC 7147.jpg": (
        "migl-ev3-20241124",
        "Registered light-blue EV3 from the rear, useful as a color and view control for the gray-blue EV2s.",
    ),
    "File:Kia EV3 Auto Zuerich 2024 DSC 6599.jpg": (
        "auto-zuerich-2024",
        "White production EV3 with front details at the 2024 Zurich show, a different edition from earlier wave events.",
    ),
    "File:Kia EV3 - 02.jpg": (
        "paris-motor-show-2024",
        "Light-colored Kia EV3 on a show stand. Same photographer and show venue as the 2026 EV2 image, in a different edition.",
    ),
}


def stage_sources():
    inventory = json.loads(CATALOG.read_bytes())
    by_title = {asset["commons_title"]: asset for asset in inventory["assets"].values()}
    require(len(by_title) == len(inventory["assets"]), "The Kia screening pool repeats file titles")
    judgments, provenance = defaultdict(dict), {}
    for title, (group, evidence) in SCREENED.items():
        item = by_title[title]
        subject = inventory["targets"][item["category"]]["id"]
        identifier = item["id"]
        judgments[subject][identifier] = 3
        provenance[identifier] = {"group": group, "captured": item["declared_capture"], "evidence": evidence}
    require(all(not inventory["assets"][key].get("support_eligible", True) for key in GALLERY_ONLY),
            "Regenerate the screening pool to reserve the two selected gallery scenes")
    ballot = {"schema": 1, "design_sha256": screening_digest(inventory), "reviewer": "technical-source-screening",
              "judgments": judgments, "provenance": provenance}
    development = json.loads((DEVELOPMENT_ADMIN / "design.json").read_bytes())
    plan = plan_sources(inventory, ballot, dict.fromkeys(PROMPTS, "test"), OUTPUT, development)
    require(not plan["shortfall"] and not plan["matched_control_shortfall"], "Insufficient EV2 captures or EV3 controls")
    earlier = [json.loads(path.read_bytes()) for path in Path("data").glob("prospective_*/design.json") if path.parent != ADMIN]
    scopes = defaultdict(set)
    for design in earlier:
        for role in MINIMUM:
            for item in design[role]:
                scopes[item["group"]].add((role, item["partition"]))
    hashes = {item["original_sha256"] for design in earlier for role in MINIMUM for item in design[role]}
    for role in MINIMUM:
        for item in plan[role]:
            require(scopes.get(item["group"], {(role, "test")}) == {(role, "test")},
                    f"EV2 capture group crosses roles or partitions: {item['group']}")
    require(not hashes & {inventory["assets"][key]["sha256"] for key in provenance}, "An earlier wave uses a proposed EV2 image")
    plan["selection"] = {"source": "technical_screening_proposal.json", "excluded_shared_event_assets": {},
                         "scope": "Seven proposed production EV2 capture groups with EV3 controls. No VIN evidence for display units."}
    write_prepared_record(ADMIN / "technical_screening_proposal.json", canonical_json(ballot))
    write_prepared_record(ADMIN / "provisional_allocation.json", canonical_json(plan))


if __name__ == "__main__":
    if MODE == "prepare":
        stage_sources()
    run_wave(MODE, ADMIN, MEDIA, REVIEW, CATALOG, OUTPUT, PROMPTS, "reviewed_ev2.json")
