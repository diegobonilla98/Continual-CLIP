import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_avata_2")
SOURCE = Path("D:/hf/prospective_avata_2_sources")
MEDIA = Path("D:/hf/prospective_avata_2_media")
REVIEW = Path("D:/hf/prospective_avata_2_review")
MODE = "prepare"
IDENTITY = "dji-avata-2"
NAME = "DJI Avata 2"
RELEASE = "https://www.dji.com/media-center/announcements/dji-launch-avata-2-en"
PROMPTS = {IDENTITY: (
    "a photograph of a DJI Avata 2 drone",
    "a photograph of a compact DJI quadcopter with built-in propeller guards",
    "a photograph of a low-profile dark gray FPV quadcopter with four circular propeller guards, an elongated "
    "central body and a small centered front camera with orange accents beside the camera",
)}
SCOPE = ("Look for the production DJI Avata 2 airframe introduced in April 2024. The aircraft may be flying, "
         "on display or carrying an accessory that leaves the production body identifiable. The original Avata, "
         "Avata 360 and DJI Neo are different designs. Use insufficient evidence if the exact body cannot be identified.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_avata_2.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "consumer drone", "date": "2024-04-11", "evidence_url": RELEASE,
               "reveal_date": "2024-04-11", "reveal_evidence_url": RELEASE, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS))


if __name__ == "__main__":
    main()
