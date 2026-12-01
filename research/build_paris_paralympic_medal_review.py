import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_paris_paralympic_medal")
SOURCE = Path("D:/hf/prospective_paris_paralympic_medal_sources")
MEDIA = Path("D:/hf/prospective_paris_paralympic_medal_media")
REVIEW = Path("D:/hf/prospective_paris_paralympic_medal_review")
MODE = "prepare"
IDENTITY = "paris-2024-paralympic-gold-medal"
NAME = "Paris 2024 Paralympic gold medal"
REVEAL = "https://www.paralympic.org/paris-2024/news/paris-2024-unveils-paralympic-and-olympic-games-medals"
FIRST_AWARD = "https://www.paralympic.org/paris-2024/news/paris-2024-top-medal-highlights-day-1"
PROMPTS = {IDENTITY: (
    "a photograph of the Paris 2024 Paralympic gold medal",
    "a photograph of a gold Paralympic medal",
    "a photograph of a gold medal with a red Paris ribbon, radiating gold ridges around a dark hexagonal insert with "
    "the Paralympic Agitos on one face, and a view looking up through the Eiffel Tower with Braille on the other face",
)}
SCOPE = ("A visible physical gold medal from the Paris 2024 Paralympic Games, including a clear display specimen. "
         "Look for a gold finish and visible evidence of the Paralympic design. The medal can show the dark hexagonal "
         "insert with Paralympic Agitos or its red ribbon, or the angular view up the Eiffel Tower with Braille. "
         "The Olympic gold medal has a similar hexagonal face and a blue ribbon. Silver, bronze and earlier Games "
         "are irrelevant. Use insufficient evidence if the finish or edition cannot be judged.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_paris_paralympic_medal.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "event awards", "date": "2024-08-29", "evidence_url": FIRST_AWARD,
               "reveal_date": "2024-02-08", "reveal_evidence_url": REVEAL, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS))


if __name__ == "__main__":
    main()
