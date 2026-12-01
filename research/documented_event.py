import json

from research.bundle_prospective_review import BALLOTS, handoff_receipt_path, make_packet, recover_ballots, save_handoff
from research.cohort_review import digest, file_sha256
from research.validate_cohort import require


TRACK = "documented_event_attribution"


def save_event_handoff(design, media, visibility, directory):
    waves = [(visibility, media, design)]
    packet, _, images, credits = make_packet(waves)
    save_handoff(waves, packet, images, credits, directory)


def event_visibility_summary(design, media, visibility, directory):
    packet, routes, _, _ = make_packet([(visibility, media, design)])
    fingerprint = packet["design_sha256"]
    receipt = json.loads(handoff_receipt_path(directory, fingerprint).read_bytes())
    archive = directory / f"relevance-{fingerprint[:16]}.zip"
    require(receipt["design_sha256"] == fingerprint and receipt["archive_sha256"] == file_sha256(archive),
            "The archived event review packet does not match its receipt")
    ballots = [json.loads((directory / filename).read_bytes()) for filename in BALLOTS]
    votes = [recover_ballots(ballot, packet, routes)[visibility] for ballot in ballots]
    require(len({vote["reviewer"].strip().casefold() for vote in votes}) == 2, "Use two independent reviewers")
    truth = {row["id"]: bool(row["concepts"]) for row in design["gallery"]}
    query = design["queries"][0]["id"]
    grades = [vote["judgments"][query] for vote in votes]
    judgments = [{"documented_positives_recognized": sum(truth[asset] and grade >= 2 for asset, grade in row.items()),
                  "documented_positives_uncertain": sum(truth[asset] and grade == 1 for asset, grade in row.items()),
                  "controls_marked_relevant": sum(not truth[asset] and grade >= 2 for asset, grade in row.items())}
                 for row in grades]
    return {"design_sha256": digest(design), "ballot_sha256": [digest(ballot) for ballot in ballots],
            "documented_membership": truth, "visual_grades": grades, "reviewer_counts": judgments}
