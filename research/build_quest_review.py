import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_quest")
SOURCE = Path("D:/hf/prospective_quest_sources")
MEDIA = Path("D:/hf/prospective_quest_media")
REVIEW = Path("D:/hf/prospective_quest_review")
MODE = "prepare"
IDENTITY = "meta-quest-3s"
NAME = "Meta Quest 3S"
REVEAL_DATE = "2024-09-25"
PRODUCTION_DATE = "2024-10-15"
EVIDENCE = "https://about.fb.com/news/2024/09/meta-quest-3s-our-most-affordable-mixed-reality-headset/"
PROMPTS = {IDENTITY: ("a photograph of a Meta Quest 3S headset", "a photograph of a white Meta mixed reality headset",
                     "a photograph of a white Meta mixed reality headset with two triangular groups of three small round sensors "
                     "near the lower corners of a rounded rectangular front face")}
SCOPE = ("The visibly identifiable physical headset exterior used by Meta Quest 3S, including official display housings "
         "that show the same faceplate. Relevance requires visible model-specific evidence such as the triangular sensor clusters. "
         "Exclude the Quest 3 and Quest 2, renderings, empty packaging and controller-only views. A view with insufficient "
         "evidence to distinguish the model is ambiguous.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_quest.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "mixed reality headset", "date": PRODUCTION_DATE, "evidence_url": EVIDENCE,
               "reveal_date": REVEAL_DATE, "reveal_evidence_url": EVIDENCE, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS))


if __name__ == "__main__":
    main()
