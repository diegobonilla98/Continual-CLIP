import json
from pathlib import Path

from research.build_product_inbox_board import build_board
from research.prepare_product_inbox import INVENTORY, save_inbox
from research.prepare_product_pilot import stage_matching_pool


OUTPUT = Path("D:/hf/prospective_winter_games_candidates")
CATALOG = INVENTORY.with_name("winter_games_artifact_inbox.json")
METADATA = INVENTORY.with_name("commons_winter_games_artifact_candidates.json")
REVEAL = "https://milanocortina2026.coni.it/en/news/milano-cortina-2026-unveils-the-torches-two-masterpieces-to-symbol-the-excellence-of-italian-design.html"
OLYMPIC = "Milano Cortina 2026 Olympic Essential torch"
PARALYMPIC = "Milano Cortina 2026 Paralympic Essential torch"
PARIS = "Paris 2024 Olympic torch"
TARGETS = {
    OLYMPIC: {
        "id": "milano-cortina-2026-olympic-torch",
        "family": "event artifact",
        "date": "2025-04-14",
        "evidence_url": REVEAL,
        "reveal_date": "2025-04-14",
        "reveal_evidence_url": REVEAL,
        "scope": "The visible blue-green Olympic edition of the Milano Cortina 2026 Essential torch. Exclude the bronze Paralympic edition alone, cauldrons, lanterns, promotional images and relay scenes without an identifiable torch body. Grade equivocal finish or a tiny torch as ambiguous.",
        "controls": [PARALYMPIC, PARIS],
        "sources": ["2026 Winter Olympics torches and torch relay"],
        "title": r"\b(?:fiaccola|fiamma|torcia|torch|tedoforo)\b",
        "exclude": r"bandiere|cauldron|cropped",
    },
}
CONTROLS = {
    PARALYMPIC: {
        "id": "milano-cortina-2026-paralympic-torch",
        "family": "event artifact",
        "date": "2025-04-14",
        "evidence_url": REVEAL,
        "scope": "The bronze Milano Cortina 2026 Paralympic Essential torch. A photo containing the blue-green Olympic torch cannot serve as a pure hard negative.",
        "sources": ["2026 Winter Paralympics torches and torch relay"],
        "title": r"torch relay arriving|viaggio della fiamma",
    },
    PARIS: {
        "id": "paris-2024-olympic-torch",
        "family": "event artifact",
        "date": "2023-07-25",
        "evidence_url": "https://parigi2024.coni.it/en/news/paris-2024-unveils-the-design-of-the-olympic-games-torch.html",
        "scope": "The symmetric champagne-colored Paris 2024 handheld torch. Exclude cauldrons and photographs where the handheld torch cannot be visually identified.",
        "sources": ["2024 Summer Olympics torches and torch relay"],
        "title": r"laval.*flamme",
    },
}
SUPPLEMENTAL = {
    OLYMPIC: (
        "File:Olympic and Paralympic torches of Milano Cortina 2026.jpg",
        "File:Fiaccola olimpica Milano Cortina 2026 a Nuoro.jpg",
        "File:Fiamma olimpica Verona 2026 (66731).jpg",
        "File:Fiamma olimpica Verona 2026 (82897).jpg",
        "File:Fiamma olimpica Verona 2026 (57856).jpg",
        "File:Fiamma olimpica Verona 2026 (32721).jpg",
        "File:Fiamma olimpica Verona 2026 (54526).jpg",
        "File:Fiamma olimpica Verona 2026 (96890).jpg",
        "File:Journey of the Olympic Flame of Milan Cortina 2026 – Vicenza (9486012).jpg",
        "File:Journey of the Olympic Flame of Milan Cortina 2026 – Vicenza (9486014).jpg",
        "File:Journey of the Olympic Flame of Milan Cortina 2026 – Vicenza (9486015).jpg",
        "File:La torcia olimpica a Busto Arsizio 1.jpg",
        "File:La torcia olimpica a Busto Arsizio 3.jpg",
        "File:Tedoforo delle olimpiadi Milano-Cortina 2026 sulla via Emilia a San Donato Milanese.jpg",
        "File:Tedoforo delle olimpiadi Milano-Cortina 2026 in via Martiri di Cefalonia a San Donato Milanese.jpg",
        "File:Fiamma olimpica in Piazzale Oberdan a Milano il 5.2.2026. - 01.jpg",
        "File:Fiamma olimpica in Piazzale Oberdan a Milano il 5.2.2026. - 03.jpg",
        "File:Viaggio della Fiamma Olimpica 2026 - Lucca 03.jpg",
        "File:Viaggio della Fiamma Olimpica 2026 - Lucca 04.jpg",
        "File:Torcia olimpica a Siracusa 17 dicembre 2025 03.jpg",
        "File:Torcia olimpica a Siracusa 17 dicembre 2025 04.jpg",
        "File:Torcia olimpica a Siracusa 17 dicembre 2025 05.jpg",
        "File:Torcia olimpica a Siracusa 17 dicembre 2025 06.jpg",
        "File:ZOH 2026 Cortina torch relay 2 Gustavo Thoeni.jpg",
        "File:ZOH 2026 Cortina torch relay 5 Gustavo Thoeni, Sofia Goggia.jpg",
    ),
    PARALYMPIC: (
        "File:Torch relay arriving in Mestre.jpg",
        "File:Viaggio della fiamma paralimpica 2026 - Mestre - 03.jpg",
        "File:Viaggio della fiamma paralimpica 2026 - Mestre - 08.jpg",
        "File:Viaggio della fiamma paralimpica 2026 - Venezia - Matilde Villa.jpg",
    ),
    PARIS: (
        "File:Laval - flamme olympique 02.jpg",
        "File:Laval - flamme olympique 04.jpg",
    ),
}
SCREENING_NOTES = {
    "File:Olympic and Paralympic torches of Milano Cortina 2026.jpg": "Both versions visible in the Osaka display. Gallery only if admitted. This is a target image, so it cannot count as a pure Paralympic control.",
    "File:Fiaccola olimpica Milano Cortina 2026 a Nuoro.jpg": "Blue-green torch shape visible in a nighttime street scene. Treat the Nuoro stop as one source group and verify that the finish remains identifiable in the full frame.",
    "File:La torcia olimpica a Busto Arsizio 1.jpg": "Clear blue-green torch in daylight. Group all Busto Arsizio views and their crops together.",
    "File:La torcia olimpica a Busto Arsizio 3.jpg": "Companion to Busto Arsizio 1, showing the same carrier and torch within seconds.",
    "File:Fiamma olimpica in Piazzale Oberdan a Milano il 5.2.2026. - 01.jpg": "Torch visible over the crowd. Treat Milan and San Donato as one conservative source group for this relay day unless separate batches are documented.",
    "File:Viaggio della Fiamma Olimpica 2026 - Lucca 03.jpg": "Daylight torch and carrier. Both Lucca frames are from the same capture session.",
    "File:Viaggio della Fiamma Olimpica 2026 - Lucca 04.jpg": "Close view of blue-green torches. Same Lucca capture session as Lucca 03.",
    "File:ZOH 2026 Cortina torch relay 2 Gustavo Thoeni.jpg": "Clear torch body in Cortina. Group all photos of this handover and cauldron lighting together.",
    "File:ZOH 2026 Cortina torch relay 5 Gustavo Thoeni, Sofia Goggia.jpg": "The blue illumination affects apparent color. Same Cortina handover as the clearer torch body in frame 2.",
    "File:Torcia olimpica a Siracusa 17 dicembre 2025 04.jpg": "The crowd obscures the lower torch body. Review as ambiguous until the exact finish and outline are evident without the caption.",
    "File:Journey of the Olympic Flame of Milan Cortina 2026 – Vicenza (9486012).jpg": "The cauldron dominates. The metadata date and source-caption date differ. Resolve the capture date and the handheld torch before admission.",
    "File:Torch relay arriving in Mestre.jpg": "Close bronze sibling with the same event clothing and a street setting. Keep as a priority pure control.",
    "File:Viaggio della fiamma paralimpica 2026 - Venezia - Matilde Villa.jpg": "Bronze sibling in a cauldron-lighting scene. Group conservatively with the earlier Mestre stop on the same relay day until the physical units are resolved.",
    "File:Laval - flamme olympique 04.jpg": "A Paris 2024 handheld torch in use. The companion Laval image is from the same outing and cannot count as a separate group.",
}


def record_screening_notes():
    inventory = json.loads(CATALOG.read_bytes())
    inventory["screening_notes"] = {key: SCREENING_NOTES[row["commons_title"]] for key, row in inventory["assets"].items()
                                    if row["commons_title"] in SCREENING_NOTES}
    for row in inventory["assets"].values():
        if row["commons_title"] == SUPPLEMENTAL[OLYMPIC][0]:
            row["support_eligible"] = False
    save_inbox(inventory, CATALOG)
    build_board(inventory, OUTPUT)


def main():
    categories = json.loads(METADATA.read_bytes())["categories"]
    stage_matching_pool(categories, TARGETS, CONTROLS, OUTPUT, CATALOG, {}, supplemental=SUPPLEMENTAL)
    record_screening_notes()


if __name__ == "__main__":
    main()
