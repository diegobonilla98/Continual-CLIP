from pathlib import Path

from research.build_heldout_product_review import run_wave
from research.prepare_bus_products import CATALOG, OUTPUT


ADMIN = Path("data/prospective_bus")
MEDIA = Path("D:/hf/prospective_bus_media")
REVIEW = Path("D:/hf/prospective_bus_review")
MODE = "prepare"
PROMPTS = {
    "byd-bd11": (
        "an exterior photo of a production BYD BD11 electric double-decker bus",
        "an exterior photo of a London electric double-decker bus",
        "an exterior photo of a London electric double-decker bus with a tall rounded upper windshield, a broad lower windshield, a thick body-colored bar across the front between decks, and clusters of small round lamps at the lower corners",
    ),
}


if __name__ == "__main__":
    run_wave(MODE, ADMIN, MEDIA, REVIEW, CATALOG, OUTPUT, PROMPTS, "reviewed_bus.json")
