import json
from pathlib import Path

from research.prepare_product_inbox import INVENTORY
from research.prepare_product_pilot import stage_matching_pool


OUTPUT = Path("D:/hf/prospective_ev2_candidates")
CATALOG = INVENTORY.with_name("ev2_product_inbox.json")
METADATA = INVENTORY.with_name("commons_2026_production_candidates.json")
REVEAL = "https://www.kia.com/ie/about-kia/news-and-events/kia-ev2-unveiled-at-brussels-motor-show/"
CONCEPT_REVEAL = "https://worldwide.kia.com/en/brand/brand-stories/ev-day-2025"
GALLERY_ONLY = ("asset-085a033dcd3711daa8b2", "asset-a1a8d3c647e958d7d215")
NOTES = {
    "asset-dc9fe53fe21e360e8cc6": "Promotional-style image. Exclude until an independent photographic source is established.",
    "asset-2b2d23453faff431610d": "Similar blue demonstration car as Bietigheim. Omit from the wave because physical separation is unresolved.",
    "asset-085a033dcd3711daa8b2": "Reserve for the gallery because the same Poznań event already supplies a Leapmotor control in a frozen gallery.",
    "asset-a1a8d3c647e958d7d215": "Reserve the uncropped red production EV2 for the gallery. The photographed fascia has no model-name plate.",
}
TARGETS = {
    "Kia EV2": {
        "id": "kia-ev2",
        "family": "compact vehicle",
        "date": "2026-01-09",
        "evidence_url": REVEAL,
        "reveal_date": "2025-02-27",
        "reveal_evidence_url": CONCEPT_REVEAL,
        "scope": "Production Kia EV2 exterior across trim levels. Exclude the 2025 Concept EV2, Kia EV3, interior-only views and images without enough of the exterior to distinguish the production model.",
        "controls": ["Kia EV3"],
        "sources": ["Kia EV2"],
        "title": r"\b(?:kia\s+)?ev2\b|기아EV2",
        "exclude": r"\bconcept\b|\binterior\b|\bcropped\b",
    },
}
CONTROLS = {
    "Kia EV3": {
        "id": "kia-ev3-control",
        "family": "compact vehicle",
        "date": "2024-05-23",
        "evidence_url": "https://prod2-press.kia.com/eu/en/home/media-resouces/press-releases/2024/Kia-EV3.html",
        "scope": "Production Kia EV3 exterior. Include trims with the same exterior generation and exclude the EV3 concept, Kia EV2, interior-only views and parts.",
        "sources": ["Kia EV3"],
        "title": r"\bkia ev3\b",
        "exclude": r"\bconcept\b|\binterior\b|\bcropped\b|charging port|\binterieur\b|\bunderbody\b",
    },
}
SUPPLEMENTAL = {
    "Kia EV2": (
        "File:기아EV2.jpg",
        "File:Kia EV2 Ditzingen Mobil 2026 IMG 5464.jpg",
        "File:Kia EV2 Ditzingen Mobil 2026 IMG 5532.jpg",
        "File:Kia EV2 front Poznań Motor Show 2026.jpg",
        "File:Kia EV2 rear Poznań Motor Show 2026.jpg",
        "File:Terminal 3, Frankfurt (20260517-P1075388).jpg",
        "File:Terminal 3, Frankfurt (20260517-P1075389).jpg",
        "File:Kia EV2 - 21 June 2026.jpg",
        "File:Kia EV2 IMG 6849.jpg",
        "File:Kia EV2 IMG 7806.jpg",
        "File:Kia EV2 IMG 8438.jpg",
        "File:Kia EV2 - Avant.jpg",
        "File:Kia EV2 - Arrière.jpg",
    ),
    "Kia EV3": (
        "File:Kia EV3 during 2025 Wikitambang.jpg",
        "File:Kia EV3 Earth – f 21042025.jpg",
        "File:Kia EV3 DSC 7147.jpg",
        "File:Kia EV3 Auto Zuerich 2024 DSC 6599.jpg",
        "File:Kia EV3 Air (2025) (54864864370).jpg",
        "File:Kia EV3 - 02.jpg",
    ),
}


def main():
    metadata = json.loads(METADATA.read_bytes())["categories"]
    stage_matching_pool(metadata, TARGETS, CONTROLS, OUTPUT, CATALOG, NOTES, supplemental=SUPPLEMENTAL,
                        gallery_only=GALLERY_ONLY)


if __name__ == "__main__":
    main()
