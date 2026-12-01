import json
from pathlib import Path

from research.prepare_product_inbox import CONSOLE, INVENTORY
from research.prepare_product_pilot import CONTROLS as EXISTING_CONTROLS, METADATA as EXISTING_METADATA, stage_matching_pool


OUTPUT = Path("D:/hf/prospective_nonvehicle_candidates")
CATALOG = INVENTORY.with_name("nonvehicle_product_inbox.json")
RESEARCH = INVENTORY.parent
TARGETS = {
    "Nintendo Switch 2": {
        "controls": ["Nintendo Switch (original)", "Nintendo Switch OLED"],
        "sources": ["Nintendo Switch 2 body candidates", "Nintendo Switch 2 Console"],
        "title": r"nintendo[ -]switch[ -]2\b|current console generation|playing-mario-kart-world",
        "exclude": r"\bsoc\b|micro[ -]?sd|nvidia|usb-c port|screen protector|450p",
        "date": "2025-04-04",
        "evidence_url": "https://www.nintendo.com/us/whatsnew/nintendo-switch-2-to-be-released-in-2025/",
        "scope": "Physical Switch 2 console body across contexts. Before the June retail release, admit only documented public hands-on units with the final console design. Exclude standalone accessories, chips, signs, and images where the unit cannot be identified.",
    },
    "iPhone Air": {
        "controls": ["iPhone 17", "iPhone 16e"],
        "sources": ["iPhone Air"],
        "title": r"iphone[ -](?:17[ -])?air\b|iphone xr and iphone air",
        "exclude": r"vector|\brender\b|wallpaper",
        "scope": "Production iPhone Air introduced in September 2025. Require the physical phone and enough evidence of its single rear camera and broad raised bar or another exact distinguishing view.",
    },
    "DJI Avata 2": {
        "id": "dji-avata-2", "family": "consumer camera drone", "date": "2024-04-11",
        "evidence_url": "https://www.dji.com/newsroom/news/dji-launch-avata-2-en",
        "scope": "The production Avata 2 airframe. Admit photographs of the drone itself. Exclude photos taken with its camera, its accessories alone, and the original Avata model.",
        "controls": ["DJI Avata (original)", "DJI Neo (original)"],
        "sources": ["DJI Avata 2"],
        "title": r"\bavata[ -]2\b|598 tianhe road",
    },
}
CONTROLS = {
    **{name: EXISTING_CONTROLS[name] for name in TARGETS["Nintendo Switch 2"]["controls"]},
    "iPhone 17": {
        "id": "iphone-17-standard", "family": "smartphone", "date": "2025-09-09",
        "evidence_url": "https://www.apple.com/newsroom/2025/09/apple-debuts-iphone-17/",
        "scope": "Standard iPhone 17 physical body. Exclude the Air, Pro, Pro Max, and packaging.",
        "sources": ["iPhone 17"], "title": r"\biphone[ -]17\b", "exclude": r"\b(?:pro|air|box|wordmark)\b",
    },
    "iPhone 16e": {
        "id": "iphone-16e", "family": "smartphone", "date": "2025-02-19",
        "evidence_url": "https://www.apple.com/newsroom/2025/02/apple-debuts-iphone-16e-a-powerful-new-member-of-the-iphone-16-family/",
        "scope": "Production iPhone 16e with the physical exterior visible. Exclude mixed-model scenes where the iPhone Air is present.",
        "sources": ["iPhone 16e"], "title": r"\biphone[ -]16e\b", "exclude": r"\b(?:air|box|wordmark)\b",
    },
    "DJI Avata (original)": {
        "id": "dji-avata-original", "family": "consumer camera drone", "date": "2022-08-25",
        "evidence_url": "https://www.dji.com/newsroom/news/dji-unveils-dji-avata-the-ultimate-immersive-drone-experience",
        "scope": "The first-generation DJI Avata airframe. Exclude Avata 2 and camera output.",
        "sources": ["DJI Avata (original model)"], "title": r"\bavata\b", "exclude": r"avata[ -]2\b",
    },
    "DJI Neo (original)": {
        "id": "dji-neo-original", "family": "consumer camera drone", "date": "2024-09-05",
        "evidence_url": "https://www.dji.com/media-center/announcements/dji-neo-us",
        "scope": "Original DJI Neo airframe. Exclude the Neo 2 and aerial images from either model.",
        "sources": ["DJI Neo (original variant)"], "title": r"\bneo\b", "exclude": r"neo[ -]2\b",
    },
}
SUPPLEMENTAL = {
    "Nintendo Switch 2": (
        "File:Nintendo Switch 2 - 54433004044.jpg",
        "File:Nintendo Switch 2 - 54431639637.jpg",
        "File:Nintendo Switch 2 20250605 HOF4745 RAW-Export.png",
        "File:InclusiveGameLab Current Console Generation CC-BY-SA.jpg",
        "File:Nintendo Switch 2-Konsole von hinten 20250605 HOF4680-HDR RAW-Export.png",
        "File:Nintendo Switch 2 - 1.jpg",
        "File:Switch 2 on desk.jpg",
        "File:Nintendo Switch 2 and 1 compared.jpg",
    ),
    "iPhone Air": (
        "File:IPhone Air backside.jpg",
        "File:IPhone 17, Air, 17 Pro, and Pro max.jpg",
        "File:IPhone 18 Pro Max and iPhone Air.jpg",
    ),
    "DJI Avata 2": (
        "File:DJI QF3W4K Avata 2 (4-12-2024).jpg",
        "File:DJI QF3W4K Avata 2 (10-12-2025).jpg",
        "File:DJI AVATA 2 - 1.jpg",
        "File:DJI Avata 2 im Flug 2025-07-18.jpg",
    ),
}
NOTES = {
    "asset-94c5cf2658e553fbc6ab": "Event video frame. Check the physical console before inclusion. Use the same source group for related New York hands-on photos.",
    "asset-1035177a7ae61149263a": "Original photo from the April 2025 hands-on event. Keep related photos from the event in one group.",
    "asset-8ce198c416b02e9bc0d9": "Shares its photographer and capture date with the other April 5 image.",
    "asset-888d8411aa73e255e596": "Edited screens in a video-derived comparison image. Keep out of the original-photograph pool.",
    "asset-72265df9bd2f0fa93268": "Power adapter and cable only. Exclude from console positives.",
    "asset-a321442c62d330b7b2c7": "Port close-up. A separate whole-device photo from this photographer is available.",
    "asset-6bff3cac4bc9f395d7bc": "The front alone shares cues with several iPhones. Check for exact iPhone Air evidence.",
    "asset-eba762f9e04d49ed3c09": "Same creator and capture date as the iPhone XR comparison. Use one session group.",
    "asset-9f98621e6a9473138a8e": "Same creator and capture date as the iPhone Air rear photo. Use one session group.",
    "asset-8d5c43c75bb4c64fb495": "Lineup of four phone models. Verify the exact Air from the image.",
    "asset-8c438f5a19cd56fabcf9": "Same creator as the 2025 flight photo. Check whether the two captures depict the same owned airframe.",
    "asset-a60302fa03dd39f9871d": "Same creator as the launch-period display photo. Check whether the two captures depict the same owned airframe.",
    "asset-8e9b490d9f0e4ac7d457": "Both console generations appear in this original photo. Use it only in the gallery.",
}


def main():
    metadata = json.loads(EXISTING_METADATA.read_bytes())["categories"]
    for name in ("commons_device_cohort_candidates.json","commons_device_control_candidates.json"):
        metadata.update(json.loads((RESEARCH/name).read_bytes())["categories"])
    metadata["Nintendo Switch 2 body candidates"] = json.loads(CONSOLE.read_bytes())
    stage_matching_pool(metadata, TARGETS, CONTROLS, OUTPUT, CATALOG, NOTES, supplemental=SUPPLEMENTAL,
                        gallery_only=("asset-8e9b490d9f0e4ac7d457",))


if __name__ == "__main__":
    main()
