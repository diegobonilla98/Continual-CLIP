from pathlib import Path

from research.build_heldout_product_review import run_wave
from research.prepare_desktop_products import CATALOG, OUTPUT


ADMIN = Path("data/prospective_desktop")
MEDIA = Path("D:/hf/prospective_desktop_media")
REVIEW = Path("D:/hf/prospective_desktop_review")
MODE = "prepare"
PROMPTS = {
    "mac-mini-2024": (
        "a photo showing the physical Apple Mac mini (2024) desktop computer",
        "a photo showing a physical Apple compact desktop computer",
        "a photo of a small silver Apple desktop box with rounded corners, a black Apple logo on top, two front USB-C ports and a front headphone jack, with no front card slot",
    ),
}


if __name__ == "__main__":
    run_wave(MODE, ADMIN, MEDIA, REVIEW, CATALOG, OUTPUT, PROMPTS, "reviewed_desktop.json")
