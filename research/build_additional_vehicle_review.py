from pathlib import Path

from research.build_heldout_product_review import run_wave
from research.prepare_additional_vehicle_products import CATALOG, OUTPUT


ADMIN = Path("data/prospective_additional_vehicles")
MEDIA = Path("D:/hf/prospective_additional_vehicle_media")
REVIEW = Path("D:/hf/prospective_additional_vehicle_review")
MODE = "prepare"
PROMPTS = {
    "xiaomi-yu7": (
        "an exterior photo of a Xiaomi YU7 production crossover",
        "an exterior photo of a Xiaomi electric crossover",
        "an exterior photo of a low wide Xiaomi electric crossover with a sloped rear roof, teardrop front lamps, and a rear lamp bar shaped like a narrow horizontal oval",
    ),
    "zeekr-7x": (
        "an exterior photo of an original-generation Zeekr 7X SUV",
        "an exterior photo of a Zeekr electric SUV",
        "an exterior photo of an upright Zeekr electric SUV with a wide dark front light panel, a tall rounded rear body, and a slim horizontal rear light strip",
    ),
    "leapmotor-b10": (
        "an exterior photo of a production Leapmotor B10 SUV",
        "an exterior photo of a Leapmotor electric SUV",
        "an exterior photo of a compact Leapmotor electric SUV with narrow segmented running lights above a dark lower bumper, rounded rear pillars, and slim red rear lights in a horizontal band",
    ),
    "hyundai-inster": (
        "an exterior photo of an electric Hyundai Inster",
        "an exterior photo of a Hyundai compact electric city SUV",
        "an exterior photo of a very short tall Hyundai electric city SUV with round main headlights, a narrow pixel-patterned black band across the nose and a full-height squared-off rear",
    ),
}


if __name__ == "__main__":
    run_wave(MODE, ADMIN, MEDIA, REVIEW, CATALOG, OUTPUT, PROMPTS, "reviewed_additional_vehicles.json")
