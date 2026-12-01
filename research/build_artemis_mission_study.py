import json
from pathlib import Path

from research.build_heldout_product_review import make_design
from research.build_named_product_review import write_prepared_record
from research.cohort_review import canonical_json, digest
from research.documented_event import TRACK, event_visibility_summary, save_event_handoff
from research.public_photo_wave import build_public_photo_plan
from research.validate_cohort import require


ADMIN = Path("data/event_artemis_mission")
SOURCE = Path("D:/hf/event_artemis_mission_sources")
MEDIA = Path("D:/hf/event_artemis_mission_media")
HANDOFF = Path("D:/hf/prospective_review_handoff/artemis_mission")
MANIFEST = ADMIN / "design.json"
SELECTION = ADMIN / "source_selection.json"
MODE = "prepare"
IDENTITY = "artemis-ii-mission"
NAME = "Artemis II mission"
START = "2026-04-01"
END = "2026-04-10"
MISSION = "https://www.nasa.gov/mission/artemis-ii/"
SCOPE = ("Find a photograph taken during or directly showing the Artemis II mission from liftoff on April 1, 2026, "
         "through initial recovery at sea on April 10. Use only visible evidence when rating it. "
         "The actual launch, onboard activity, lunar flyby and recovery qualify. Prelaunch, rehearsals and other missions "
         "are outside the time scope. Use grade 1 when the pixels give insufficient evidence of the specific mission or phase.")
PROMPTS = {IDENTITY: (
    "a photograph taken during or directly showing the Artemis II mission",
    "a documentary photograph of a crewed spaceflight from launch through recovery",
    "a documentary photo of four astronauts aboard an Orion capsule on a lunar flyby mission, their launch on an SLS rocket, "
    "a view toward the Moon or Earth from Orion, or their Pacific Ocean capsule recovery",
)}


def design_for(selection):
    plan = build_public_photo_plan(selection, SOURCE, ADMIN, IDENTITY, START)
    controls = sorted({row["control_id"] for row in plan["gallery"] if "control_id" in row})
    details = {"id": IDENTITY, "family": "space missions", "date": START, "scope": SCOPE, "evidence_url": MISSION,
               "matched_control_ids": controls}
    design = make_design({"targets": {NAME: details}}, {**plan, "source_selection": selection}, SOURCE, MEDIA, PROMPTS)
    design["queries"][0]["text"] = SCOPE
    return {**design, "analysis_track": TRACK, "source_selection_sha256": digest(selection)}


def main():
    visibility = ADMIN / "visibility.json"
    if MODE == "summarize_visibility":
        design = json.loads(MANIFEST.read_bytes())
        summary = event_visibility_summary(design, MEDIA, visibility, HANDOFF)
        write_prepared_record(visibility, canonical_json(summary))
        return
    require(MODE == "prepare", "Choose prepare or summarize_visibility")
    design = design_for(json.loads(SELECTION.read_bytes()))
    write_prepared_record(MANIFEST, canonical_json(design))
    save_event_handoff(design, MEDIA, visibility, HANDOFF)
    print(digest(design))


if __name__ == "__main__":
    main()
