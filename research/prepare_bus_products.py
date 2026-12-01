import json
from pathlib import Path

from research.prepare_product_inbox import INVENTORY
from research.prepare_product_pilot import stage_matching_pool


OUTPUT = Path("D:/hf/prospective_bus_candidates")
CATALOG = INVENTORY.with_name("bus_product_inbox.json")
METADATA = INVENTORY.with_name("commons_bus_product_candidates.json")
EBD = "EBD class London buses in Go-Ahead London Mk4 TfL roundel electric cleaner air mark livery"
TARGETS = {
    "BYD BD11": {
        "id": "byd-bd11", "family": "city bus", "date": "2024-05-21",
        "evidence_url": "https://www.bydeurope.com/article/464",
        "scope": "Production BYD BD11 with BYD's double-decker body for London. Require the identifiable exterior of an independently numbered bus. Exclude the BYD–Alexander Dennis Enviro400EV and standalone chassis.",
        "controls": ["BYD–Alexander Dennis Enviro400EV", "Volvo BZL Electric double-decker"],
        "sources": [EBD, "EBD class London buses on route 129", "EBD class London buses on route 188"],
        "title": r"ebd\d+|\bbyd bd11\b",
        "exclude": r"\bcropped\b|\binterior\b|\b84 and 94\b",
    },
}
CONTROLS = {
    "BYD–Alexander Dennis Enviro400EV": {
        "id": "byd-adl-enviro400ev", "family": "city bus", "date": "2023-07-06",
        "evidence_url": "https://www.alexander-dennis.com/go-ahead-london-adds-nearly-300-electric-buses-from-byd-alexander-dennis-partnership-in-2023/",
        "scope": "Original production BYD D8UR-DD with Alexander Dennis Enviro400EV double-decker body. Exclude the later in-house Enviro400EV, single-deck Enviro200EV and BYD BD11.",
        "sources": ["EA class London buses in Arriva Mk5 TfL roundel electric cleaner air mark livery",
                    "BCE class London buses in First Mk4 TfL roundel electric cleaner air mark livery",
                    "Buses at London Waterloo station"],
        "title": r"\b(?:ea\d+|bce\d+|d8ur-dd)\b", "exclude": r"\bcropped\b|\binterior\b",
    },
    "Volvo BZL Electric double-decker": {
        "id": "volvo-bzl-electric-dd", "family": "city bus", "date": "2022-01-01",
        "evidence_url": "https://www.volvobuses.com/content/dam/volvo-buses/markets/united-kingdom/Data%20sheet%20BZL%20DD%20Electric%20EN%202021.pdf",
        "scope": "Volvo BZL Electric double-decker with the MCV D113 EV body. Use red London service buses. Exclude single-deck BZLs and interior or parts shots.",
        "sources": ["MCV D113 EV on Volvo BZL buses in the United Kingdom"],
        "title": r"stagecoach london|\b861\d{2}\b|vmde\d+",
        "exclude": r"\bcropped\b|interior|driver training",
    },
}
SUPPLEMENTAL = {
    "BYD BD11": (
        "File:Blue Triangle GAL - EBD36 - Route 101.jpg",
        "File:EBD79 on route 129 - 2025-04-07.jpg",
        "File:(GBR-London) Go-Ahead London EBD54 LF74TVO 473 2025-06-13.jpg",
        "File:2024 BYD BD11 - Go-Ahead London - EBD18 - Route 368.jpg",
        "File:LY25 EVP, Waterloo Road, London, September 16th 2025.jpg",
        "File:LF74 TZB, Station Road, Lewisham, September 18th 2025.jpg",
        "File:GAL London Central 188 EBD131.jpg",
        "File:London Central - BYD BD11 - LF75OTZ.jpg",
        "File:LF75OTM Go-Ahead London EBD116 BYD B11E02 (55252532821).jpg",
    ),
    "BYD–Alexander Dennis Enviro400EV": (
        "File:London General - BYD D8UR-DD ADL Enviro400EV - LF20XNG.jpg",
        "File:Arriva London South - EA16 - Route 319.jpg",
        "File:First Bus London - BCE47054 - Route 148X.jpg",
    ),
    "Volvo BZL Electric double-decker": (
        "File:Stagecoach London - 86196 - Route 58.jpg",
        "File:SL Lea Int Bus Company 86182.jpg",
        "File:SCL 277 86199.jpg",
    ),
}
GALLERY_ONLY = ("asset-45f515e36b8a37103ae3", "asset-a91dfcc5ae3879cf0b17")
NOTES = {
    "asset-45f515e36b8a37103ae3": "Reserve the January 4 outing for the gallery, together with the Volvo BZL from the same photographer and date.",
    "asset-a91dfcc5ae3879cf0b17": "Reserve the December 27 Waterloo outing for the gallery, together with the earlier-design electric double-decker photographed two minutes later.",
    "asset-7804dca55951518da4a6": "Several buses in the frame. The second vehicle could not be independently identified.",
    "asset-4c823529ced8fe3ab057": "Several buses in the frame. The background vehicle could not be independently identified.",
}


def main():
    metadata = json.loads(METADATA.read_bytes())["categories"]
    stage_matching_pool(metadata, TARGETS, CONTROLS, OUTPUT, CATALOG, NOTES, supplemental=SUPPLEMENTAL,
                        gallery_only=GALLERY_ONLY)


if __name__ == "__main__":
    main()
