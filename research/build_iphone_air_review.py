import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_iphone_air")
SOURCE = Path("D:/hf/prospective_iphone_air_sources")
MEDIA = Path("D:/hf/prospective_iphone_air_media")
REVIEW = Path("D:/hf/prospective_iphone_air_review")
MODE = "prepare"
IDENTITY = "iphone-air"
NAME = "iPhone Air"
RELEASE = "https://www.apple.com/newsroom/2025/09/introducing-iphone-air-a-powerful-new-iphone-with-a-breakthrough-design/"
PROMPTS = {IDENTITY: (
    "a photograph of an Apple iPhone Air",
    "a photograph of an Apple smartphone",
    "a photograph of an Apple smartphone with a very thin polished frame and a wide rounded raised bar "
    "across the upper rear with one large camera at one end and a flash toward the other end",
)}
SCOPE = ("Look for the original Apple iPhone Air introduced in 2025, in any finish. Use the visible phone. "
         "A retail security tether is allowed. Other iPhones, including the 17, 17 Pro and 16e, are different models. "
         "Use insufficient evidence if the exact model cannot be identified.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_iphone_air.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "smartphone", "date": "2025-09-09", "evidence_url": RELEASE,
               "reveal_date": "2025-09-09", "reveal_evidence_url": RELEASE, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS,
                                   allow_noncommercial_support=True))


if __name__ == "__main__":
    main()
