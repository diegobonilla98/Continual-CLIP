import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_robot")
SOURCE = Path("D:/hf/prospective_robot_sources")
MEDIA = Path("D:/hf/prospective_robot_media")
REVIEW = Path("D:/hf/prospective_robot_review")
MODE = "prepare"
IDENTITY = "unitree-g1"
NAME = "Unitree G1"
REVEAL_DATE = "2024-05-13"
PRODUCTION_DATE = "2024-08-19"
REVEAL = "https://www.unitree.com/operate/g1/"
PRODUCTION = "https://www.unitree.com/news1/"
PROMPTS = {IDENTITY: ("a photo of a physical Unitree G1 humanoid robot", "a photo of a compact humanoid robot",
                     "a photo of a compact humanoid robot with a rounded dark inset oval face, a tapered silver chest, "
                     "a narrow dark waist and exposed black joints between silver limb panels")}
SCOPE = ("A photograph where the production Unitree G1 humanoid body is visually identifiable, including the EDU "
         "configuration and a G1 with alternate hands or a mounted camera when its distinguishing exterior is visible. "
         "Other Unitree bodies and other humanoids are wrong targets. Exclude simulations, renderings, and model parts alone. "
         "An obscured body with insufficient identifying evidence is ambiguous.")


def main():
    design_path = ADMIN / "design.json"
    if MODE == "merge":
        finish_packet(json.loads(design_path.read_bytes()), REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_robot.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "humanoid robot", "date": PRODUCTION_DATE, "evidence_url": PRODUCTION,
               "reveal_date": REVEAL_DATE, "reveal_evidence_url": REVEAL, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS))


if __name__ == "__main__":
    main()
