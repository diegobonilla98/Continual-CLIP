import json
from pathlib import Path

from research.build_heldout_product_review import make_design
from research.build_named_product_review import write_prepared_record
from research.cohort_review import canonical_json, digest
from research.documented_event import TRACK, event_visibility_summary, save_event_handoff
from research.public_photo_wave import build_public_photo_plan
from research.validate_cohort import require


ADMIN = Path("data/event_club_world_cup")
SOURCE = Path("D:/hf/event_club_world_cup_sources")
MEDIA = Path("D:/hf/event_club_world_cup_media")
HANDOFF = Path("D:/hf/prospective_review_handoff/club_world_cup_2025")
MANIFEST = ADMIN / "design.json"
SELECTION = ADMIN / "source_selection.json"
FIXTURES = ADMIN / "official_fixtures.json"
MODE = "prepare"
IDENTITY = "2025-fifa-club-world-cup"
NAME = "2025 FIFA Club World Cup"
START, END = "2025-06-14", "2025-07-13"
EVIDENCE = "https://fifaclubworldcup25.hospitality.fifa.com/scores/"
SCOPE = ("Find a photo of a played 2025 FIFA Club World Cup match or its official on-field ceremony in the United States. "
         "The 2025 Concacaf Gold Cup and 2026 national-team FIFA World Cup are separate events. "
         "A trophy displayed away from the games is outside scope. Use grade 1 if the visible scene is compatible but "
         "does not identify the tournament.")
PROMPTS = {IDENTITY: (
    "a photograph of a 2025 FIFA Club World Cup match or its official on-field ceremony",
    "a photograph of a soccer match or an official ceremony at a stadium",
    "a photograph of international professional soccer clubs playing on a green pitch in a U.S. stadium, "
    "with grandstands and tournament signage, or an official on-field ceremony for such a match",
)}


def fixture_days(schedule):
    fixtures = schedule["fixtures"]
    require(schedule["schema"] == 1 and schedule["official_result_url"] == EVIDENCE and len(fixtures) == 63
            and {row["match"] for row in fixtures} == set(range(1, 64)),
            "Use the frozen FIFA record of all 63 tournament fixtures")
    days = {(row["date"], row["venue"]) for row in fixtures}
    dates = sorted({captured for captured, _ in days})
    require(dates[0] == START and dates[-1] == END and len({venue for _, venue in days}) == 12,
            "Unexpected FIFA schedule venues or dates")
    return days


def validate_selection(selection, schedule):
    fixture_days(schedule)
    fixtures = {row["match"]: row for row in schedule["fixtures"]}
    require(len({row["group"] for row in selection}) == len(selection), "Use one photograph per documented event capture group")
    selected_matches = [row["match_number"] for row in selection if "match_number" in row]
    require(len(set(selected_matches)) == len(selected_matches) and set(selected_matches) <= fixtures.keys(),
            "Use one photograph per official tournament fixture")
    enrollment = {row["venue"] for row in selection if row["role"] == "support"}
    heldout = {row["venue"] for row in selection if row["role"] == "gallery" and "control_id" not in row}
    require(len(heldout) >= 2 and not enrollment.intersection(heldout), "Hold out at least two positive gallery stadiums")
    for row in selection:
        require(row["venue"] and row["venue_evidence"].startswith("https://"), f"Missing venue evidence for {row['id']}")
        if "control_id" in row:
            require("match_number" not in row, f"A control cannot be attributed to an official match: {row['id']}")
        else:
            match = fixtures[row["match_number"]]
            require((match["date"], match["venue"]) == (row["captured"], row["venue"]),
                    f"Official match does not match the capture metadata for {row['id']}")
    competing_fixtures = [row for row in selection if row.get("control_id") == "2025-concacaf-gold-cup"]
    require(len(competing_fixtures) >= 2 and all(START <= row["captured"] <= END for row in competing_fixtures),
            "Include two independent match controls inside the tournament date window")


def design_for(selection, schedule):
    validate_selection(selection, schedule)
    plan = build_public_photo_plan(selection, SOURCE, ADMIN, IDENTITY, START)
    controls = sorted({row["control_id"] for row in plan["gallery"] if "control_id" in row})
    details = {"id": IDENTITY, "family": "association football tournaments", "date": START, "scope": SCOPE,
               "evidence_url": EVIDENCE, "matched_control_ids": controls}
    design = make_design({"targets": {NAME: details}}, {**plan, "source_selection": selection}, SOURCE, MEDIA, PROMPTS)
    design["queries"][0]["text"] = SCOPE
    return {**design, "analysis_track": TRACK, "source_selection_sha256": digest(selection), "fixture_schedule_sha256": digest(schedule)}


def main():
    visibility = ADMIN / "visibility.json"
    if MODE == "summarize_visibility":
        design = json.loads(MANIFEST.read_bytes())
        summary = event_visibility_summary(design, MEDIA, visibility, HANDOFF)
        write_prepared_record(visibility, canonical_json(summary))
        return
    require(MODE == "prepare", "Choose prepare or summarize_visibility")
    design = design_for(json.loads(SELECTION.read_bytes()), json.loads(FIXTURES.read_bytes()))
    write_prepared_record(MANIFEST, canonical_json(design))
    save_event_handoff(design, MEDIA, visibility, HANDOFF)
    print(digest(design))


if __name__ == "__main__":
    main()
