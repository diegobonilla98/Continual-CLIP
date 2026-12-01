import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_pico_2")
SOURCE = Path("D:/hf/prospective_pico_2_sources")
MEDIA = Path("D:/hf/prospective_pico_2_media")
REVIEW = Path("D:/hf/prospective_pico_2_review")
MODE = "prepare"
IDENTITY = "raspberry-pi-pico-2"
NAME = "Raspberry Pi Pico 2"
RELEASE = "https://www.raspberrypi.com/news/raspberry-pi-pico-2-our-new-5-microcontroller-board-on-sale-now/"
PROMPTS = {IDENTITY: (
    "a photograph of a standard Raspberry Pi Pico 2 microcontroller board",
    "a photograph of a small microcontroller development board",
    "a photograph of a narrow green microcontroller board with two lines of gold contacts, a micro USB socket "
    "at one end, an exposed square processor, a small white button and a white raspberry emblem",
)}
SCOPE = ("Look for the official standard Pico 2 board. A USB cable, soldered header pins or a breadboard are allowed. "
         "Look for the Pico 2 marking on the main board or clearly visible model-specific details. "
         "The first-generation Pico and boards with the Pico 2 W marking or its metal radio shield are different models. "
         "Use insufficient evidence if the exact board cannot be identified.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_pico_2.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "microcontroller development board", "date": "2024-08-08",
               "evidence_url": RELEASE, "reveal_date": "2024-08-08", "reveal_evidence_url": RELEASE, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS,
                                   allow_noncommercial_support=True))


if __name__ == "__main__":
    main()
