import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_paris_medal")
SOURCE = Path("D:/hf/prospective_paris_medal_sources")
MEDIA = Path("D:/hf/prospective_paris_medal_media")
REVIEW = Path("D:/hf/prospective_paris_medal_review")
MODE = "prepare"
IDENTITY = "paris-2024-olympic-gold-medal"
NAME = "Paris 2024 Olympic gold medal"
REVEAL = "https://www.olympics.com/ioc/news/paris-2024-olympic-paralympic-medals-reveal-eiffel-tower"
FIRST_AWARD = "https://www.issf-sports.org/news/4395"
PROMPTS = {IDENTITY: (
    "a photograph of the Paris 2024 Olympic gold medal",
    "a photograph of a gold Olympic medal",
    "a gold medal with a blue Paris ribbon, radiating ridges and a dark hexagonal Eiffel Tower iron insert "
    "on one face and winged Nike and the Olympic rings on the other face",
)}
SCOPE = ("A visible physical Olympic gold medal from Paris 2024, including a clear display specimen. "
         "Look for a gold finish and evidence of the Olympic edition, such as the blue Olympic ribbon with the shared "
         "hexagonal design, or the Olympic face with winged Nike. Silver, bronze, earlier Olympic editions and necklaces "
         "are irrelevant. The Paralympic gold medal has a similar hexagonal face and a red ribbon. Use the insufficient "
         "evidence grade when the medal is hidden or the finish or edition cannot be judged.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_paris_medal.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "event awards", "date": "2024-07-27", "evidence_url": FIRST_AWARD,
               "reveal_date": "2024-02-08", "reveal_evidence_url": REVEAL, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS))


if __name__ == "__main__":
    main()
