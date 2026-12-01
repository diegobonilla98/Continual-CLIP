import json
from pathlib import Path

from research.prepare_product_inbox import INVENTORY, NEXT_METADATA
from research.prepare_product_pilot import stage_matching_pool


OUTPUT = Path("D:/hf/prospective_heldout_candidates")
CATALOG = INVENTORY.with_name("heldout_product_inbox.json")
CONTROL_METADATA = INVENTORY.with_name("commons_heldout_control_candidates.json")
TARGETS = {
    "BMW iX3 (NA5)": {
        "controls": ["BMW iX3 (G08)", "BMW iX3 Long Wheelbase (NA6)"],
        "sources": ["BMW iX3 NA5"], "title": r"\bix3\b|media stage auto 2025",
        "exclude": r"\bna6\b|\b50l\b|wheel|grille|headlight|panoramic idrive",
        "scope": "The production BMW iX3 NA5 standard wheelbase. Exclude G08, the Neue Klasse X concept and the long-wheelbase NA6. Source evidence must resolve wheelbase if scale is ambiguous.",
    },
    "Mercedes-Benz CLA (C174)": {
        "controls": ["Mercedes-Benz CLA (C118)", "Mercedes-Benz CLA Shooting Brake (X174)"],
        "sources": ["Mercedes-Benz C174"], "title": r"\b(?:cla|cla250|c174)\b",
        "exclude": r"\b(?:lwb|180)\b|shooting brake",
        "scope": "The standard-wheelbase production C174 electric CLA sedan. Exclude the long-wheelbase model, Shooting Brake and C118. Confirm electric architecture from body details and source when needed.",
    },
    "Suzuki e Vitara": {
        "controls": ["Suzuki Vitara (LY)", "Toyota Urban Cruiser (electric)"],
        "sources": ["Suzuki e Vitara"], "title": r"e[ -]?vitara|japan-mobility-show|suzuki, auto",
        "exclude": r"eaxle|embrem|emblem|tire wheel|concept",
    },
    "Nissan Leaf (third generation)": {
        "controls": ["Nissan Leaf (ZE1)", "Nissan Ariya"],
        "sources": ["Nissan Leaf (ZE2)"], "title": r"\bleaf\b|japan-mobility-show|cleveland auto show",
        "exclude": r"under the bonnet|powertrain|battery pack",
    },
}
CONTROLS = {
    "BMW iX3 (G08)": {
        "id": "bmw-ix3-g08", "family": "compact vehicle", "date": "2020-07-14",
        "evidence_url": "https://www.press.bmwgroup.com/china/article/detail/T0312525ZH_CN/%E5%88%9B%E6%96%B0%E7%BA%AF%E7%94%B5%E5%8A%A8bmw-ix3%E5%85%A8%E7%90%83%E9%A6%96%E5%8F%91",
        "scope": "Production first-generation BMW iX3 G08. Include original and facelift. Exclude the 2018 show car.",
        "sources": ["BMW iX3 G08"], "title": r"\bix3\b", "exclude": r"steering|charge port|tire wheel|headlight|concept",
    },
    "BMW iX3 Long Wheelbase (NA6)": {
        "id": "bmw-ix3-na6", "family": "compact vehicle", "date": "2026-04-22",
        "evidence_url": "https://www.press.bmwgroup.com/china/article/attachment/T0457305ZH_CN/647640",
        "scope": "Production long-wheelbase BMW iX3 NA6. Exclude the standard-wheelbase NA5.",
        "sources": [], "title": r"\bix3\b",
    },
    "Mercedes-Benz CLA (C118)": {
        "id": "mercedes-cla-c118", "family": "compact vehicle", "date": "2019-01-08",
        "evidence_url": "https://media.mercedes-benz.com/article/739503ff-b897-4d52-b9ea-3a3d22bef4c4",
        "scope": "Previous-generation C118 CLA sedan, including relevant trims. Exclude Shooting Brake.",
        "sources": ["Mercedes-Benz C118"], "title": r"\b(?:cla|c118)\b", "exclude": r"interior|shooting brake|trunk|headlight",
    },
    "Mercedes-Benz CLA Shooting Brake (X174)": {
        "id": "mercedes-cla-x174", "family": "compact vehicle", "date": "2025-07-15",
        "evidence_url": "https://media.mercedes-benz.com/en/article/634e7912-d659-461a-8c19-b622458b02bf",
        "scope": "Production X174 CLA electric Shooting Brake. Use the estate roofline to separate it from the C174 sedan.",
        "sources": ["Mercedes-Benz X174"], "title": r"\b(?:cla|x174)\b", "exclude": r"interior|trunk|headlight",
    },
    "Suzuki Vitara (LY)": {
        "id": "suzuki-vitara-ly", "family": "compact vehicle", "date": "2014-10-02",
        "evidence_url": "https://www.globalsuzuki.com/globalnews/2014/1003.html",
        "scope": "Fourth-generation Suzuki Vitara (LY) exterior, including non-plug-in hybrid trims. Exclude e Vitara.",
        "sources": ["Suzuki Vitara (4th generation)"], "title": r"\b(?:vitara|escudo)\b", "exclude": r"interior|engine|underbody|cargo",
    },
    "Toyota Urban Cruiser (electric)": {
        "id": "toyota-urban-cruiser-electric", "family": "compact vehicle", "date": "2025-01-10",
        "evidence_url": "https://newsroom.toyota.eu/world-premiere-of-the-all-new-toyota-urban-cruiser/",
        "scope": "Toyota's current battery-electric Urban Cruiser, the platform sibling of the Suzuki e Vitara. Exclude earlier vehicles using the Urban Cruiser name.",
        "sources": ["Toyota Urban Cruiser (electric)"], "title": r"\burban cruiser\b", "exclude": r"interior|trunk|drivetrain",
    },
    "Nissan Leaf (ZE1)": {
        "id": "nissan-leaf-ze1", "family": "compact vehicle", "date": "2017-09-06",
        "evidence_url": "https://global.nissannews.com/ja-JP/releases/170906-01-e",
        "scope": "Second-generation Nissan Leaf ZE1 exterior, including exterior facelifts. Exclude the third-generation ZE2.",
        "sources": ["Nissan Leaf (ZE1)"], "title": r"\bleaf\b", "exclude": r"interior|powertrain|engine|headlight|ze2",
    },
    "Nissan Ariya": {
        "id": "nissan-ariya", "family": "compact vehicle", "date": "2020-07-15",
        "evidence_url": "https://global.nissannews.com/en/releases/nissan-introduces-ariya-electric-crossover",
        "scope": "Production Ariya exterior. Exclude the earlier concept and related concept show cars.",
        "sources": ["Nissan Ariya"], "title": r"\bariya\b", "exclude": r"interior|concept|headlight|engine|powertrain",
    },
}
RECLASSIFIED = {
    "asset-fc118cbbc2485415dbd9": "BMW iX3 Long Wheelbase (NA6)",
    "asset-7b5e467ba264bb90a271": "BMW iX3 Long Wheelbase (NA6)",
}
SUPPLEMENTAL = {
    "Mercedes-Benz CLA (C174)": ("File:Mercedes-Benz C174 350 4Matic autoMOBIL Tübingen 2025 DSC 2757.jpg",),
    "Suzuki e Vitara": ("File:Suzuki e Vitara IMG 5857.jpg", "File:Suzuki e Vitara Z 4WD.jpg",
                        "File:Suzuki e Vitara Sindelfingen 2026 IMG 8247.jpg"),
    "Nissan Leaf (third generation)": ("File:Nissan Leaf (ZE2) IMG 6889.jpg", "File:2027 Nissan Leaf au grand week-end auto Saint-Hyacinthe 2026.jpg",
                                     "File:2026 Nissan Leaf B7 G.jpg", "File:Nissan Leaf B7 G (front three-quarter view) at LaLaport Kadoma.jpg"),
    "Toyota Urban Cruiser (electric)": ("File:Toyota Urban Cruiser Lounge (III) – f 05042026.jpg",
                                         "File:Toyota Urban Cruiser (electric) IMG 6610.jpg"),
}
NOTES = {
    "asset-fc118cbbc2485415dbd9": "The broad NA5 category includes this long-wheelbase NA6. Review it as a matched control.",
    "asset-7b5e467ba264bb90a271": "The 50L variant belongs to the NA6 long-wheelbase family. Review it as a matched control.",
    "asset-0a994045a4f5ca726197": "Auto Zürich 2025 is represented in development. Confirm the event and use the shared capture group auto-zurich-2025 where applicable.",
    "asset-9f57ecd5d8bdf58f2e8a": "Auto Zürich 2025 is represented in development. Use the shared capture group auto-zurich-2025.",
    "asset-13e290e8658f44a0ead3": "Auto Zürich 2025 is represented in development. Use the shared capture group auto-zurich-2025.",
    "asset-de7c5121cb2bb7bffab7": "Salon auto Lanaudière 2025 is represented in development. Use the shared capture group lanaudiere-auto-show-2025.",
    "asset-696f1e533fc13cf27f60": "The car is distant and behind a fence. Exact electric model recognition is uncertain from the image.",
    "asset-fe96a59930eeff2b40f5": "Wikimedia credits a frame from an automotive video. Verify the original production car and capture before admission.",
    "asset-b5bd6c7b6187a22f1722": "Interior door controls only. Exclude from the production-exterior pool.",
    "asset-d51de3939a1a916dd37b": "Charging flap close-up. The exact model cannot be judged from the whole vehicle.",
    "asset-f75462bc34269b0038bf": "Wheel close-up from a preproduction vehicle. Exclude from the whole-vehicle control pool.",
}
KNOWN_GROUPS = {
    "asset-0a994045a4f5ca726197": "auto-zurich-2025",
    "asset-9f57ecd5d8bdf58f2e8a": "auto-zurich-2025",
    "asset-13e290e8658f44a0ead3": "auto-zurich-2025",
    "asset-de7c5121cb2bb7bffab7": "lanaudiere-auto-show-2025",
    "asset-fc094e46ff421c1a4f60": "iaa-mobility-munich-2025",
    "asset-d9367cc37109b194709a": "iaa-mobility-munich-2025",
    "asset-c3d14633f368e8120df5": "iaa-mobility-munich-2025",
    "asset-99168d08c25289ed4a9a": "iaa-mobility-munich-2025",
    "asset-4861a0116687017bbd96": "iaa-mobility-munich-2025",
    "asset-1938747450e6d8a06f16": "japan-mobility-show-tokyo-2025",
    "asset-a3e07aa64047b6f93e66": "auto-zurich-2025",
    "asset-d4c6f5252de22ac22a69": "m93-urban-cruiser-20260405",
    "asset-1cc389da8c17b5de5e60": "m93-urban-cruiser-20260405",
    "asset-fdf4cc5e77c9ba5476f7": "automobil-tuebingen-2025",
    "asset-1e2209f1312182b181d1": "automobil-tuebingen-2025",
    "asset-4e79d715781533639c41": "japan-mobility-show-tokyo-2025",
    "asset-b5bd6c7b6187a22f1722": "japan-mobility-show-tokyo-2025",
}


def main():
    metadata = json.loads(NEXT_METADATA.read_bytes())["categories"]
    metadata.update(json.loads(CONTROL_METADATA.read_bytes())["categories"])
    stage_matching_pool(metadata, TARGETS, CONTROLS, OUTPUT, CATALOG, NOTES, RECLASSIFIED, SUPPLEMENTAL, KNOWN_GROUPS)


if __name__ == "__main__":
    main()
