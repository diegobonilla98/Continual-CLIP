import json
from collections import defaultdict
from pathlib import Path

from research.build_heldout_product_review import make_design
from research.build_named_product_review import write_prepared_record
from research.cohort_review import canonical_json, finish_packet, prepare
from research.public_photo_wave import build_public_photo_plan
from research.validate_cohort import require


ADMIN = Path("data/event_paris_cauldron")
SOURCE = Path("D:/hf/event_paris_cauldron_sources")
MEDIA = Path("D:/hf/event_paris_cauldron_media")
REVIEW = Path("D:/hf/event_paris_cauldron_review")
MODE = "prepare"
TRACK = "event_configuration_photographic_generalization"
IDENTITY = "paris-2024-olympic-cauldron"
NAME = "Paris 2024 Olympic cauldron"
REVEAL_DATE = "2024-07-26"
REVEAL = "https://www.olympics.com/ioc/news/paris-2024-olympic-games-opening-ceremony-flame-cauldron"
STATES = {
    "airborne": ("with the illuminated ring off its platform and visibly suspended above the ground",
                 "with its glowing ring and balloon suspended above the platform"),
    "grounded": ("with the ring visibly resting at platform level, with or without illumination",
                 "with the ring at the platform and its tethered balloon above it"),
}
SCOPE = ("The Paris 2024 cauldron installation in the Tuileries, including its documented later seasonal returns. "
         "Identify the balloon and ring assembly or their distinctive configuration. Other balloons, a separate relay torch "
         "or lamp, renders and unrelated landmarks are irrelevant. Use insufficient evidence if the installation cannot be identified.")
BASE_PROMPT = "a photograph of the Paris 2024 Olympic cauldron"
COARSE_PROMPT = "a photograph of a tethered balloon and circular cauldron"
DETAILED_PROMPT = "a silver spherical balloon tethered to a circular mist ring above the round Tuileries basin"
PROMPTS = {IDENTITY: (BASE_PROMPT, COARSE_PROMPT, DETAILED_PROMPT)}


def build_design(selection):
    plan = build_public_photo_plan(selection, SOURCE, ADMIN, IDENTITY, REVEAL_DATE)
    require({row["visual_state"] for row in plan["support"]} == {"grounded"}, "Enroll the cauldron in its grounded state")
    groups = defaultdict(set)
    for row in (*plan["support"], *plan["gallery"]):
        if row["concepts"]:
            require(row["group"] == f"paris-cauldron-{row['captured']}", "Keep all photos of the same Tuileries day in one group")
    for row in plan["gallery"]:
        if row["concepts"]:
            require(row["visual_state"] in STATES, "Specify the observed cauldron state")
            key = row["group"], row["credit"]
            groups[key].add(row["visual_state"])
    pairs = sorted({group for (group, _), states in groups.items() if states == STATES.keys()})
    require(len(pairs) >= 2, "Find at least two gallery outings with both states from the same photographer")
    control_ids = sorted({row["control_id"] for row in plan["gallery"] if row.get("control_id")})
    concept = {"id": IDENTITY, "family": "event installation", "date": REVEAL_DATE, "evidence_url": REVEAL,
               "scope": SCOPE, "matched_control_ids": control_ids}
    design = make_design({"targets": {NAME: concept}}, {**plan, "source_selection": selection}, SOURCE, MEDIA, PROMPTS)
    design["analysis_track"] = TRACK
    design["matched_state_groups"] = pairs
    design["concepts"][0]["referent_unit"] = "the named installation across appearances in the Tuileries"
    base = design["queries"][0]
    base["text"] = f"Find photos of the {NAME}. {SCOPE} Either grounded or airborne is relevant."
    for state, (visible, description) in STATES.items():
        design["queries"].append({**base, "id": f"{IDENTITY}-{state}", "kind": "hidden_modifier", "visual_state": state,
                                  "text": f"Find photos of the {NAME} {visible}. {SCOPE} The position of the ring determines "
                                          "the state. If the position is hidden, grade insufficient evidence.",
                                  "model_text": {"requested": f"{BASE_PROMPT} {visible}",
                                                 "coarse": f"{COARSE_PROMPT} {visible}",
                                                 "detailed": f"a photograph of {DETAILED_PROMPT} {description}"}})
    return design


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        require(design["analysis_track"] == TRACK, "Use the event-configuration review design")
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_event.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    selection = json.loads((ADMIN / "source_selection.json").read_bytes())
    design = build_design(selection)
    write_prepared_record(ADMIN / "design.json", canonical_json(design))
    print(prepare(design, MEDIA, REVIEW, ADMIN / "credits.json"))


if __name__ == "__main__":
    main()
