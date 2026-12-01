import json
from collections import defaultdict
from pathlib import Path

from research.build_additional_vehicle_review import ADMIN, PROMPTS
from research.build_named_product_review import ADMIN as DEVELOPMENT_ADMIN, write_prepared_record
from research.build_product_inbox_board import screening_digest
from research.cohort_review import canonical_json
from research.cohort_sources import MINIMUM, plan_sources
from research.prepare_additional_vehicle_products import CATALOG, OUTPUT
from research.validate_cohort import require


EARLIER_DESIGNS = (
    DEVELOPMENT_ADMIN / "design.json",
    Path("data/prospective_heldout/design.json"),
    Path("data/prospective_console/design.json"),
)
SCREENED_CAPTURES = {
    "d6bd6b6e": ("prevot-yu7-max-20260118", "Creator's original Flickr car-spotting series, with a mauve Max parked outdoors."),
    "5e8ef67b": ("llamas-yu7-20260315", "Own-work daylight capture of a silver YU7 from the side and rear."),
    "a9b08a52": ("guangzhou-auto-show-2025", "November Guangzhou Auto Show, with the silver YU7 fully visible."),
    "6d29ddde": ("yu7-zamoskvorechye-20260715", "Moscow street series in Zamoskvorechye, with a green YU7."),
    "0532e725": ("bi-yu7-garage-20251029", "Own-work parking garage capture of a silver YU7 from the rear."),
    "39a10b44": ("yu7-fudi-woli-city-20251221", "Orange YU7 at the Fudi Woli City display in Shanghai."),
    "a3f3b88b": ("yu7-tianhe-20250713", "Creator's white YU7 Max photographed outside Meilin Tiandi in Tianhe, Guangzhou."),
    "9b102e0c": ("yu7-zhengdong-mixc-20250702", "Mauve YU7 publicly displayed outside the Xiaomi store at Zhengdong MIXC."),
    "a46f0c84": ("zeekr-house-khon-kaen-20250820", "Own-work original front fascia at Zeekr House in Khon Kaen."),
    "a4dc011c": ("llamas-makati-20260125", "White original-fascia 7X outdoors. Grouped conservatively with the creator's same-morning Makati B10 capture."),
    "0357b118": ("jacd-zeekr7x-20241115", "Own-work white first-generation 7X in an indoor display before the refresh."),
    "16cb4215": ("zeekr7x-bondi-20260206", "Source identifies a 2025 model photographed in Bondi. Side and fascia match the original design."),
    "66e89218": ("quzhouliulian-zeekr7x-20241228", "Own-work green original-fascia 7X on a road in December 2024."),
    "b1b4241b": ("zeekr7x-moscow-20250815", "Own-work downtown Moscow series showing a dark green original 7X from the rear."),
    "4596bdd3": ("vipnumber-zeekr7x-20250825", "Licensed PlatesMania source showing an original brown 7X from the front."),
    "55814424": ("prevot-b10-20251126", "Creator's original Flickr series showing rear body of a mauve B10 outdoors."),
    "8e3f5c6a": ("leapmotor-ratchayothin-20251011", "Purple B10 photographed at the Ratchayothin dealership in Bangkok."),
    "32e60a15": ("b10-avellino-20260723", "Daylight outdoor capture of a blue B10 in Avellino."),
    "e53a1529": ("singapore-motorshow-2026", "Black B10 at the January Singapore Motorshow at Suntec."),
    "25ca6a41": ("b10-neu-ulm-20260927", "White B10 parked outdoors in Neu-Ulm."),
    "c3d02817": ("jacd-b10-20261027", "Own-work full B10 at the curb with a visible front fascia."),
    "583164a1": ("m93-b10-20260125", "Own-work blue B10 rear on a European street. Vehicle and setting differ from the distinct same-day capture in Makati."),
    "672d3b08": ("inster-filderstadt-20260315", "Creator's white Inster on an outdoor street in Filderstadt with the rear lamps visible."),
    "57240589": ("charles-inster-20250728", "Original Flickr photo identifies the white electric Inster. The other foreground car makes this a gallery-only capture."),
    "e8f42cd0": ("ludegoev-inster-20240917", "Own-work purple Inster exhibit showing the electric front fascia and pixel-light band."),
    "2a34e4d4": ("osaka-auto-messe-2025", "Osaka Auto Messe Lounge, with charging port and electric lights visible."),
    "0acdf6c8": ("inster-neu-ulm-20250428", "Green electric Inster photographed outdoors at a Neu-Ulm dealership."),
    "af1d10a6": ("m93-inster-20260214", "Orange Inster Prime photographed outdoors with the electric front fascia visible."),
    "bf5dcf36": ("inster-minatomirai-showroom", "Orange Japanese Inster at the Minatomirai showroom. Kept one image from this venue to avoid a venue shortcut."),
    "67bece88": ("su7-xujiahui-20260505", "Blue Xiaomi SU7 sedan on Hongqiao Road in Shanghai."),
    "a16114f7": ("artur-random-su7-max-20240912", "Own-work street capture of a blue SU7 Max sedan in Moscow."),
    "49f28bd5": ("su7-penglai-yantai-20250516", "SU7 sedan with Tianjin plates photographed in Penglai, Yantai."),
    "709cd410": ("crave-su7-20250819", "Own-work rear of a white production SU7."),
    "ec77f6df": ("model-y-sandvika-20250604", "Refreshed Model Y rear parked in Sandvika."),
    "388ec34d": ("model-y-grand-green-osaka-20260213", "Blue refreshed Model Y at a Grand Green Osaka outdoor display."),
    "892bdc9a": ("zeekr-x-central-festival-eastville-20240720", "Zeekr X at Central Festival Eastville with sharply divided front lighting."),
    "c792a795": ("jacd-zeekrx-20250410", "Own-work green Zeekr X compact SUV from the rear."),
    "14981744": ("blume-zeekrx-almaty-20240331", "Green Zeekr X street photograph in Almaty."),
    "c6239b07": ("danjer-zeekr007-20260511", "Licensed brown Zeekr 007 sedan from the front side."),
    "0e1dd669": ("evnerd-zeekr007-20240409", "Own-work silver Zeekr 007 sedan with front visible."),
    "3fb4ea38": ("zeekr007-makatayev-20250403", "Blue Zeekr 007 sedan photographed on Makatayev Street in Almaty."),
    "b2eb5f77": ("c10-st-brieuc-20250809", "White C10 parked in St. Brieuc and photographed from the rear."),
    "11b39d48": ("calreyn-c10-20250906", "Own-work white C10 front parked outside a brick building."),
    "7b48f008": ("thailand-motor-expo-2024", "White C10 Design in Impact Challenger Hall, November 2024."),
    "8524820a": ("migl-b05-leonberg-20260823", "Grey B05 hatchback photographed in Leonberg."),
    "ac79c7c2": ("jacd-lafa5-20260404", "Own-work white production Lafa 5, the B05's Chinese-market name."),
    "79518df9": ("poznan-motor-show-2026", "Yellow production B05 at the Poznan Motor Show."),
    "44d35613": ("benespit-casper-20211015", "Own-work original combustion Casper with perforated front panel and steel wheels, captured in 2021."),
    "8b624dd2": ("damian-casper-active-20211016", "Own-work 2021 Casper Active AX1 in an indoor garage with a distinct wheel design."),
}
EXCLUSIONS = {
    "2b41fdfb": "IAA Mobility 2025 already represented in the first held-out wave.",
    "5ac80478": "IAA Mobility 2025 and interior-only.",
    "3460c9c8": "Auto Zurich 2025 already represented in development.",
    "548bccbd": "IAA Mobility 2025 already represented in the first held-out wave.",
    "2a171280": "Auto Zurich 2025 already represented in development.",
    "fa3481a0": "Auto Zurich 2026 already represented in the first held-out wave. Exact original generation also unresolved.",
    "5f611a06": "Auto Zurich 2024 already represented in development.",
    "3e573ebb": "Auto Zurich 2024 and detail-only.",
    "85978cc4": "MYLE Festival 2025 already represented in development.",
    "d8687d55": "Lanaudiere Auto Show 2025 already represented in development.",
    "37abe674": "Auto Zurich 2025 and interior-only.",
    "66bd13fe": "Conservatively linked to the Zeekr photographer's same-day Makati capture.",
    "7d8086f4": "Early auto-show video derivative avoided for the original-production cohort.",
    "a28fa560": "Distant rear view with insufficient evidence about the 7X generation.",
    "6d2fa6d0": "Wide mall roadshow shot dominated by the installation and giant model lettering.",
    "c5329a0f": "People and brand stand dominate the photo of the Expo Auto Chino vehicle.",
    "e2495ce0": "Promotional camouflage changes the target's visible surface.",
    "49c9303e": "Large INSTER lettering printed on the vehicle body.",
    "a85f0a40": "Same Minatomirai showroom as the selected capture, with a conspicuous model card.",
    "c814d05c": "Collision-repair photo of a refreshed Model Y missing the front bumper.",
}


def main():
    inventory = json.loads(CATALOG.read_bytes())
    by_prefix = {key[6:14]: key for key in inventory["assets"]}
    require(len(by_prefix) == len(inventory["assets"]), "Ambiguous asset prefix in this screening pool")
    judgments, provenance = defaultdict(dict), {}
    for prefix, (group, evidence) in SCREENED_CAPTURES.items():
        identifier = by_prefix[prefix]
        asset = inventory["assets"][identifier]
        subject = inventory["targets"][asset["category"]]["id"]
        judgments[subject][identifier] = 3
        provenance[identifier] = {"group": group, "captured": asset["declared_capture"], "evidence": evidence}
    screened = {"schema": 1, "design_sha256": screening_digest(inventory), "reviewer": "technical-source-screening",
                "judgments": judgments, "provenance": provenance}
    earlier = [json.loads(path.read_bytes()) for path in EARLIER_DESIGNS]
    used_groups = {row["group"] for design in earlier for role in MINIMUM for row in design[role]}
    used_hashes = {row["original_sha256"] for design in earlier for role in MINIMUM for row in design[role]}
    plan = plan_sources(inventory, screened, dict.fromkeys(PROMPTS, "test"), OUTPUT, earlier[0])
    require(not plan["shortfall"] and not plan["matched_control_shortfall"], f"Incomplete source proposal: {plan['shortfall']}, {plan['matched_control_shortfall']}")
    approved = {identifier for subject in judgments.values() for identifier in subject}
    require(not used_groups & {row["group"] for row in provenance.values()}, "An earlier wave used a proposed capture group")
    require(not used_hashes & {inventory["assets"][key]["sha256"] for key in approved}, "An earlier wave used a proposed photo")
    plan["selection"] = {"source": "technical_screening_proposal.json",
                         "scope": "Exact production exteriors and scoped controls. Provisional capture evidence without independent relevance judgments.",
                         "excluded_shared_event_assets": {},
                         "screening_exclusions": {by_prefix[prefix]: reason for prefix, reason in EXCLUSIONS.items()}}
    ADMIN.mkdir(parents=True, exist_ok=True)
    write_prepared_record(ADMIN / "technical_screening_proposal.json", canonical_json(screened))
    write_prepared_record(ADMIN / "provisional_allocation.json", canonical_json(plan))
    print(json.dumps({key: plan[key] for key in ("allocated_groups_by_identity", "matched_control_groups_by_identity")}, indent=2))


if __name__ == "__main__":
    main()
