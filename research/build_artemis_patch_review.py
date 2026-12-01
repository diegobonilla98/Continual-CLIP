import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_artemis_patch")
SOURCE = Path("D:/hf/prospective_artemis_patch_sources")
MEDIA = Path("D:/hf/prospective_artemis_patch_media")
REVIEW = Path("D:/hf/prospective_artemis_patch_review")
MODE = "prepare"
IDENTITY = "artemis-ii-crew-mission-emblem"
NAME = "Artemis II crew mission emblem"
REVEAL = "https://www.nasa.gov/image-article/artemis-ii-insignia-honors-all/"
PROMPTS = {IDENTITY: (
    "a photograph of the Artemis II crew mission emblem",
    "a photograph of a space mission badge or emblem",
    "a photograph of a tall dark angular space mission emblem showing a gray cratered Moon and blue Earth, "
    "with a red diagonal sweep across outlined blue lettering and crew names along the lower edges",
)}
SCOPE = ("Look for the exact crew emblem on a photographed patch, prop, print, projection or screen. "
         "The angular dark emblem shows a cratered Moon, a smaller blue Earth, and a red stroke across stylized "
         "blue lettering. A photograph containing this emblem and other emblems can be relevant. "
         "The general Artemis program mark and other mission emblems are irrelevant. Use insufficient evidence if the design is unclear.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_artemis_patch.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "mission emblems", "date": "2025-04-02", "evidence_url": REVEAL,
               "reveal_date": "2025-04-02", "reveal_evidence_url": REVEAL, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS))


if __name__ == "__main__":
    main()
