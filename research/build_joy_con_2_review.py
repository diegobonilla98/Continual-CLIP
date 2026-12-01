import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_joy_con_2")
SOURCE = Path("D:/hf/prospective_joy_con_2_sources")
MEDIA = Path("D:/hf/prospective_joy_con_2_media")
REVIEW = Path("D:/hf/prospective_joy_con_2_review")
MODE = "prepare"
IDENTITY = "nintendo-joy-con-2"
NAME = "Nintendo Joy-Con 2 controller"
REVEAL = "https://www.nintendo.co.jp/corporate/release/en/2025/250116.html"
HANDS_ON = "https://www.nintendo.co.jp/ir/pdf/2025/250801_2e.pdf"
PROMPTS = {IDENTITY: (
    "a photo showing a physical Nintendo Joy-Con 2 controller detached from the console tablet",
    "a photo showing a physical split handheld game controller detached from the console tablet",
    "a photo showing a slim rounded game controller with an analog thumbstick, four small round face buttons, "
    "colored detail along its straight magnetic attachment edge, and a dark front shell, detached from the console tablet",
)}
SCOPE = ("Look for at least one recognizable Joy-Con 2 controller detached from the console tablet. "
         "A pair, a single left or right controller, and controllers clipped into a separate grip qualify. "
         "Look for the dark rounded housing and colored magnetic connection edge or thumbstick accent. "
         "The right controller has a small C button. The original rail-mounted Joy-Con, the one-piece Pro Controller "
         "and internal parts alone are irrelevant. A photo can contain both generations if a detached Joy-Con 2 "
         "is distinguishable. Use insufficient evidence if the generation or hardware is unclear.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_joy_con_2.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "game controller", "date": "2025-04-04", "evidence_url": HANDS_ON,
               "reveal_date": "2025-01-16", "reveal_evidence_url": REVEAL, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS))


if __name__ == "__main__":
    main()
