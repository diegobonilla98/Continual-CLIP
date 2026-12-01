import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_fuxing")
SOURCE = Path("D:/hf/prospective_fuxing_sources")
MEDIA = Path("D:/hf/prospective_fuxing_media")
REVIEW = Path("D:/hf/prospective_fuxing_review")
MODE = "prepare"
IDENTITY = "china-railway-cr400af-s"
NAME = "China Railway Fuxing CR400AF-S"
EVIDENCE = "https://m.thepaper.cn/newsDetail_forward_28734249"
PROMPTS = {IDENTITY: (
    "an exterior photograph of a China Railway Fuxing CR400AF-S trainset",
    "an exterior photograph of a Chinese high-speed trainset",
    "an exterior photograph of a streamlined silver Chinese high-speed train with a tapered nose, a dark windshield "
    "and sweeping red and yellow lines along the windows and front end",
)}
SCOPE = ("Look for the upgraded standard CR400AF-S Fuxing trainset. Individual four-digit unit numbers can differ. "
         "The CR400AF-Z predecessor and longer CR400AF-AZ, CR400AF-AS and CR400AF-BS variants are separate models. "
         "A visible CR400AF-S model inscription can establish identity. The shared silver body, gold emblem and red and "
         "yellow livery give insufficient evidence on their own.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_fuxing.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "high-speed trainset", "date": "2024-09-13", "evidence_url": EVIDENCE,
               "reveal_date": "2024-09-13", "reveal_evidence_url": EVIDENCE, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS))


if __name__ == "__main__":
    main()
