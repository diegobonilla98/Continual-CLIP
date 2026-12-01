import json
from pathlib import Path

from research.prepare_product_inbox import INVENTORY
from research.prepare_product_pilot import stage_matching_pool


OUTPUT = Path("D:/hf/prospective_additional_vehicle_candidates")
CATALOG = INVENTORY.with_name("additional_vehicle_product_inbox.json")
METADATA = INVENTORY.with_name("commons_china_ev_controls.json")
ZEEKR_REPORT = "https://www.geelyauto.com.hk/wp-content/uploads/2024/04/20240426-Annual-Report-2023_E.pdf"
TARGETS = {
    "Xiaomi YU7": {
        "controls": ["Xiaomi SU7", "Tesla Model Y (2025 facelift)"],
        "sources": ["Xiaomi YU7"], "title": r"\byu7\b",
        "exclude": r"interior|trunk|dashboard|prototype|\bcutaway\b",
        "date": "2025-06-26", "evidence_url": "https://new.c.mi.com/global/post/1742424",
        "reveal_date": "2025-05-22", "reveal_evidence_url": "https://www.mi.com/sg/discover/article?id=4951",
        "scope": "Production Xiaomi YU7 crossover exterior as sold, including Max trim. Exclude the SU7 sedan, pre-launch displays and vehicle parts.",
    },
    "Zeekr 7X": {
        "controls": ["Zeekr X", "Zeekr 007"],
        "sources": ["Zeekr 7X"], "title": r"zeekr[ -]7x\b|auto 2026, zurich",
        "exclude": r"interior|trunk|dashboard|facelift|underbody",
        "scope": "Original production Zeekr 7X exterior. Exclude later facelift, Zeekr 007, Zeekr X, and images without enough body details to resolve the generation.",
    },
    "Leapmotor B10": {
        "controls": ["Leapmotor C10", "Leapmotor B05"],
        "sources": ["Leapmotor B10"], "title": r"\bb10\b|expo auto chino",
        "exclude": r"interior|trunk|dashboard|cutaway|camouflage",
        "date": "2025-04-10",
        "evidence_url": "https://www.media.stellantis.com/em-en/leapmotor/press/leapmotor-showcase-at-shanghai-auto-show-b01-premiere-and-b10-launch",
        "reveal_date": "2024-10-14",
        "reveal_evidence_url": "https://www.media.stellantis.com/em-en/leapmotor/press/leapmotor-b10-makes-global-debut-at-the-paris-motor-show",
        "scope": "Production Leapmotor B10 SUV exterior. Exclude the C10, B05 hatchback, pre-launch vehicles and show camouflage that obscures identifying features.",
    },
    "Hyundai Inster": {
        "controls": ["Hyundai Casper (combustion)"],
        "sources": ["Hyundai Inster"], "title": r"\binster\b|auto 2024, zurich",
        "exclude": r"interior|trunk|dashboard|underbody",
        "reveal_date": "2024-06-11", "reveal_evidence_url": "https://www.hyundai.com/worldwide/en/newsroom/detail/0000000778",
        "scope": "Electric Hyundai Inster production exterior, including the equivalent Casper Electric when visually supported. Exclude the combustion Casper and images too partial to resolve that distinction.",
    },
}
CONTROLS = {
    "Xiaomi SU7": {
        "id": "xiaomi-su7", "family": "large vehicle", "date": "2023-12-28",
        "evidence_url": "https://new.c.mi.com/global/post/2332187",
        "scope": "Production Xiaomi SU7 sedan exterior. Exclude YU7, prototypes, and unrelated race cars.",
        "sources": ["Xiaomi SU7"], "title": r"\bsu7\b", "exclude": r"interior|trunk|dashboard|\bultra\b|prototype",
    },
    "Tesla Model Y (2025 facelift)": {
        "id": "tesla-model-y-facelift-control", "family": "large vehicle", "date": "2025-04-01",
        "evidence_url": "https://www.tesla.com/learn/introducing-new-model-y",
        "scope": "Refreshed production Tesla Model Y crossover with the 2025 exterior. Exclude earlier Model Y and the Model 3.",
        "sources": ["Tesla Model Y (2025)"], "title": r"\bmodel y\b", "exclude": r"interior|trunk|dashboard|model 3",
    },
    "Zeekr X": {
        "id": "zeekr-x", "family": "compact vehicle", "date": "2023-12-31",
        "evidence_url": ZEEKR_REPORT,
        "scope": "Zeekr X production compact SUV exterior. Exclude Zeekr 7X and other numbered models.",
        "sources": ["Zeekr X"], "title": r"\bzeekr x\b", "exclude": r"interior|trunk|dashboard|underbody",
    },
    "Zeekr 007": {
        "id": "zeekr-007", "family": "large vehicle", "date": "2023-12-31",
        "evidence_url": ZEEKR_REPORT,
        "scope": "Zeekr 007 production electric sedan exterior. Exclude 007 GT wagon, Zeekr 7X and concept vehicles.",
        "sources": ["Zeekr 007"], "title": r"\b007\b", "exclude": r"\bgt\b|interior|trunk|dashboard|underbody",
    },
    "Leapmotor C10": {
        "id": "leapmotor-c10", "family": "large vehicle", "date": "2024-10-01",
        "evidence_url": "https://www.media.stellantis.com/uk-en/corporate/press/leapmotor-international-introduces-the-uk-s-best-value-electric-cars",
        "scope": "Production Leapmotor C10 SUV exterior. Exclude the smaller B10, interior views and prototypes.",
        "sources": ["Leapmotor C10"], "title": r"\bc10\b", "exclude": r"interior|trunk|dashboard|underbody",
    },
    "Leapmotor B05": {
        "id": "leapmotor-b05", "family": "compact vehicle", "date": "2025-11-07",
        "evidence_url": "https://www.media.stellantis.com/be-fr/leapmotor/press/leapmotor-achieves-record-breaking-october-with-over-70-000-vehicles-delivered-in-china",
        "scope": "Production Leapmotor B05 hatchback, also sold as Lafa 5. Exclude the B10 SUV and unfinished show vehicles.",
        "sources": ["Leapmotor B05", "Leapmotor Lafa 5"], "title": r"\bb05\b|\blafa[ -]?5\b", "exclude": r"interior|trunk|dashboard|underbody",
    },
    "Hyundai Casper (combustion)": {
        "id": "hyundai-casper-ice", "family": "compact vehicle", "date": "2021-10-01",
        "evidence_url": "https://www.hyundai.com/kr/ko/brand/brandstory/heritage/2021-casper",
        "scope": "The combustion Hyundai Casper. Exclude Casper Electric, its European Inster equivalent, and mixed photographs containing either electric version.",
        "sources": ["Hyundai Casper", "Hyundai Casper (AX1)"], "title": r"\bcasper\b", "exclude": r"\b(?:electric|inster|ev)\b|interior|dashboard",
    },
}
GALLERY_ONLY = ("asset-57240589f3cb91655631",)


def main():
    metadata = json.loads(METADATA.read_bytes())["categories"]
    stage_matching_pool(metadata, TARGETS, CONTROLS, OUTPUT, CATALOG, {}, gallery_only=GALLERY_ONLY)


if __name__ == "__main__":
    main()
