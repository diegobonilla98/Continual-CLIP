from pathlib import Path

from research.build_heldout_product_review import run_wave
from research.prepare_nonvehicle_products import CATALOG, OUTPUT


ADMIN = Path("data/prospective_console")
MEDIA = Path("D:/hf/prospective_console_media")
REVIEW = Path("D:/hf/prospective_console_review")
MODE = "prepare"
PROMPTS = {
    "nintendo-switch-2": (
        "a photo showing a physical Nintendo Switch 2 console",
        "a photo showing a physical Nintendo handheld game console",
        "a photo showing a physical Nintendo handheld console with a broad rectangular black tablet, dark detachable controllers with colored rings around the sticks, and a wide rear kickstand",
    ),
}


if __name__ == "__main__":
    run_wave(MODE, ADMIN, MEDIA, REVIEW, CATALOG, OUTPUT, PROMPTS, "reviewed_console.json")
