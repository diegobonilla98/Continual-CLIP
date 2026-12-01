import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_galaxy_s25_ultra")
SOURCE = Path("D:/hf/prospective_galaxy_s25_ultra_sources")
MEDIA = Path("D:/hf/prospective_galaxy_s25_ultra_media")
REVIEW = Path("D:/hf/prospective_galaxy_s25_ultra_review")
MODE = "prepare"
IDENTITY = "samsung-galaxy-s25-ultra"
NAME = "Samsung Galaxy S25 Ultra"
RELEASE = "https://news.samsung.com/us/samsung-galaxy-s25-series-sets-standard-of-ai-phone-true-ai-companion-unpacked2025/"
PROMPTS = {IDENTITY: (
    "a photograph of a Samsung Galaxy S25 Ultra",
    "a photograph of a Samsung Galaxy smartphone",
    "a photograph of a flat-sided Samsung smartphone with slightly rounded corners and separate dark circular rear "
    "camera rings, with three large circles in a vertical row and two small circles alongside them",
)}
SCOPE = ("Look for the Galaxy S25 Ultra introduced in 2025, in any finish. Use the visible handset. "
         "A retail security tether is allowed. The S24 Ultra and S26 Ultra are different models. "
         "Use insufficient evidence if the exact generation cannot be identified.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_galaxy_s25_ultra.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "smartphone", "date": "2025-01-22", "evidence_url": RELEASE,
               "reveal_date": "2025-01-22", "reveal_evidence_url": RELEASE, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS,
                                   allow_noncommercial_support=True))


if __name__ == "__main__":
    main()
