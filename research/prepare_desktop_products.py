import json
from pathlib import Path

from research.prepare_product_inbox import INVENTORY
from research.prepare_product_pilot import stage_matching_pool


OUTPUT = Path("D:/hf/prospective_desktop_candidates")
CATALOG = INVENTORY.with_name("desktop_product_inbox.json")
METADATA = INVENTORY.with_name("commons_desktop_product_candidates.json")
GALLERY_ONLY = ("asset-04dc8aae85695ec9848b",)
TARGETS = {
    "Apple Mac mini (2024)": {
        "id": "mac-mini-2024", "family": "compact desktop computer", "date": "2024-11-08",
        "evidence_url": "https://www.apple.com/newsroom/2024/10/apples-new-mac-mini-is-more-mighty-more-mini-and-built-for-apple-intelligence/",
        "reveal_date": "2024-10-29",
        "reveal_evidence_url": "https://www.apple.com/newsroom/2024/10/apples-new-mac-mini-is-more-mighty-more-mini-and-built-for-apple-intelligence/",
        "scope": "Apple's redesigned 2024 Mac mini enclosure, shared by M4 and M4 Pro. Exclude the older thin Mac mini case, Mac Studio, bare components and screenshots.",
        "controls": ["Apple Mac mini (2018)", "Apple Mac Studio"],
        "sources": ["Mac mini M4"], "title": r"mac\s*mini.*\.jpg$", "exclude": r"button|bottom|cropped|teardown",
    },
}
CONTROLS = {
    "Apple Mac mini (2018)": {
        "id": "mac-mini-2018", "family": "compact desktop computer", "date": "2018-11-07",
        "evidence_url": "https://www.apple.com/newsroom/2018/10/new-mac-mini-packs-a-huge-punch/",
        "scope": "The older low-profile 2018 Mac mini housing. Include rear and front views of intact devices. Exclude the 2024 enclosure and stand-alone parts.",
        "sources": ["Mac mini (2018)"], "title": r"mac\s*mini\b", "exclude": r"teardown|lead|cropped",
    },
    "Apple Mac Studio": {
        "id": "mac-studio", "family": "compact desktop computer", "date": "2022-03-18",
        "evidence_url": "https://www.apple.com/newsroom/2022/03/apple-unveils-all-new-mac-studio-and-studio-display/",
        "scope": "Apple Mac Studio chassis. Keep views of identifiable full desktop computers. Exclude display-only photos, detail-only shots and photos where the 2024 Mac mini is present.",
        "sources": ["Mac Studio"], "title": r"mac studio", "exclude": r"\bmini\b|\bdetail\b",
    },
}
SUPPLEMENTAL = {
    "Apple Mac mini (2024)": (
        "File:Mac mini 2024.jpg",
        "File:M4 Mac mini.jpg",
        "File:M4 Mac mini - 1.jpg",
        "File:MacMiniM4.jpg",
        "File:Mac mini (M4, 2024) - Backside.jpg",
        "File:Mac mini M4 2024-11-16 1.jpg",
        "File:Mac mini M4 2024-11-16 2.jpg",
        "File:Mac mini M4 2024-12-19 1.jpg",
        "File:Mac mini M4 2024-12-19 2.jpg",
        "File:Mac mini and Mac Studio - 1.jpg",
        "File:Apple Studio Display 2024.jpg",
    ),
    "Apple Mac mini (2018)": (
        "File:Mac Mini (2018).jpg",
        "File:Mac mini 2018.jpg",
        "File:Mac mini (2018) + 64GB Memory (50333782751).jpg",
    ),
    "Apple Mac Studio": (
        "File:Mac Studio (2022) front.jpg",
        "File:Mac Studio - 1.jpg",
        "File:Mac Studio with Studio Display, Magic Keyboard, and Magic Trackpad in Apple Store.jpg",
        "File:Back of a Mac Studio.jpg",
    ),
}


def main():
    metadata = json.loads(METADATA.read_bytes())["categories"]
    stage_matching_pool(metadata, TARGETS, CONTROLS, OUTPUT, CATALOG, {}, supplemental=SUPPLEMENTAL,
                        gallery_only=GALLERY_ONLY)


if __name__ == "__main__":
    main()
