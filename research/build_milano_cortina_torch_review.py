import json
from pathlib import Path

from research.cohort_review import finish_packet
from research.public_photo_wave import prepare_public_photo_wave
from research.validate_cohort import require


ADMIN = Path("data/prospective_milano_cortina_torch")
SOURCE = Path("D:/hf/prospective_milano_cortina_torch_sources")
MEDIA = Path("D:/hf/prospective_milano_cortina_torch_media")
REVIEW = Path("D:/hf/prospective_milano_cortina_torch_review")
MODE = "prepare"
IDENTITY = "milano-cortina-2026-olympic-torch"
NAME = "Milano Cortina 2026 Olympic Essential torch"
RELEASE = "https://milanocortina2026.coni.it/en/news/milano-cortina-2026-unveils-the-torches-two-masterpieces-to-symbol-the-excellence-of-italian-design.html"
PROMPTS = {IDENTITY: (
    "a photograph of the Milano Cortina 2026 Olympic Essential torch",
    "a photograph of a handheld Olympic relay torch",
    "a photograph of a long handheld Olympic relay torch with a reflective blue-green metal body, a narrow neck "
    "below a wide flared mouth, and a slender straight handle, lit or unlit",
)}
SCOPE = ("Look for the official handheld Olympic Essential torch introduced in April 2025, lit or unlit. "
         "It has a reflective blue-green finish. A physical display of the official torch is allowed. "
         "The bronze Paralympic edition, the Paris 2024 torch, cauldrons and lanterns are different designs. "
         "Use insufficient evidence if the exact torch cannot be identified.")


def main():
    if MODE == "merge":
        design = json.loads((ADMIN / "design.json").read_bytes())
        finish_packet(design, REVIEW, ADMIN / "credits.json", ADMIN / "reviewed_milano_cortina_torch.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    concept = {"id": IDENTITY, "family": "event artifact", "date": "2025-04-14", "evidence_url": RELEASE,
               "reveal_date": "2025-04-14", "reveal_evidence_url": RELEASE, "scope": SCOPE}
    print(prepare_public_photo_wave(ADMIN, SOURCE, MEDIA, REVIEW, NAME, concept, PROMPTS))


if __name__ == "__main__":
    main()
