import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_trionda")
SOURCE = Path("D:/hf/prospective_trionda_sources")
MEDIA = Path("D:/hf/prospective_trionda_media")
REVIEW = Path("D:/hf/prospective_trionda_review")
MODE = "prepare"
IDENTITY = "adidas-trionda"
NAME = "Adidas Trionda"
REVEAL_DATE = "2025-10-02"
PRODUCTION_DATE = "2025-10-03"
REVEAL = "https://www.fifa.com/en/tournaments/mens/worldcup/canadamexicousa2026/articles/official-match-ball-trionda"
PRODUCTION = ("https://news.adidas.com/football/adidas-unveils--trionda----the-official-match-ball-of-the-fifa-world-cup26-/s/"
              "27042e3a-12ba-482d-8839-8a96e056b33e")
PROMPTS = {IDENTITY: ("a photograph of the standard multicolour Adidas Trionda football", "a photograph of an Adidas match football",
                     "a photograph of a white Adidas match football with broad curved red, green and blue waves and detailed "
                     "geometric motifs including a maple leaf and a star in the coloured sections")}
SCOPE = ("A photograph of an identifiable physical Adidas Trionda football with the original red, green and blue FIFA World "
         "Cup 26 design. The query covers this visual design across retail tiers. Exclude the gold, white and black Trionda Final, "
         "older World Cup balls, packaging alone, digital artwork and giant public installations. Grade an indistinct ball as ambiguous.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_trionda.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "sporting equipment", "date": PRODUCTION_DATE, "evidence_url": PRODUCTION,
               "reveal_date": REVEAL_DATE, "reveal_evidence_url": REVEAL, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS))


if __name__ == "__main__":
    main()
