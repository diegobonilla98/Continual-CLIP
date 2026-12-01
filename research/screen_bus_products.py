import json
from collections import defaultdict
from pathlib import Path

from research.build_bus_review import ADMIN, PROMPTS
from research.build_named_product_review import ADMIN as DEVELOPMENT_ADMIN, write_prepared_record
from research.build_product_inbox_board import screening_digest
from research.cohort_review import canonical_json
from research.cohort_sources import MINIMUM, plan_sources
from research.prepare_bus_products import CATALOG, OUTPUT
from research.validate_cohort import require


SCREENED_CAPTURES = {
    "asset-45f515e36b8a37103ae3": (
        "aubrey-east-london-20250104", "uk-bus-reg:lf74tua",
        "Beckton bus station, EBD36. Same photographer's January 4 East London outing as the Upton Park Volvo control. Gallery only.",
    ),
    "asset-ee2fb3bd44c2ca9f4090": (
        "sludge-west-silvertown-20250407", "uk-bus-reg:lf74twz",
        "West Silvertown elevated exterior of EBD79. Distinct bus and source from the other date and location groups.",
    ),
    "asset-087c4f5770f022a9453e": (
        "s5a-stratford-20250613", "uk-bus-reg:lf74tvo",
        "Broadside and front of EBD54 outside Stratford station. A small part of a second bus is visible behind it. The single identifiable BD11 is centered.",
    ),
    "asset-604386842c87c7c00285": (
        "llewelyn-barking-20250712", "uk-bus-reg:lf74tzu",
        "Complete EBD18 at Barking station on route 368. This exterior has clear headlamps and intact body geometry.",
    ),
    "asset-5a8028584f84cd7d184e": (
        "taylor-lewisham-20250918", "uk-bus-reg:lf74tzb",
        "September 18 view of one identifiable BD11 on Station Road in Lewisham. Use registration because the fleet-number text has a transcription error.",
    ),
    "asset-a91dfcc5ae3879cf0b17": (
        "mattblack-waterloo-20251227", "uk-bus-reg:lf75otz",
        "Front of LF75OTZ in the Waterloo outing. Same photographer, date and area as the earlier BYD–ADL captured two minutes later. Gallery only.",
    ),
    "asset-a12af7c5b7b2c20129ff": (
        "km-north-greenwich-20260414", "uk-bus-reg:lf75otm",
        "Uncropped Flickr original of EBD116 on route 188 at North Greenwich. Confirmed vehicle and registration in the source description.",
    ),
    "asset-8743e1cd82238062b9b8": (
        "mattblack-waterloo-20251227", "uk-bus-reg:lf20xng",
        "Predecessor BYD D8UR-DD Enviro400EV on the Bakerloop, from the same photographer and outing as LF75OTZ. Brown and white livery.",
    ),
    "asset-705e5af47f22fc93f41c": (
        "aubrey-chelsea-20261003", "uk-bus-reg:lg71dko",
        "Red Enviro400EV with BYD D8UR-DD chassis on route 319. Source provides plate and body designation.",
    ),
    "asset-6db57a7a622a790d05f9": (
        "aubrey-vauxhall-20260830", "uk-bus-reg:lg71dwo",
        "Red original BYD–ADL Enviro400EV near Vauxhall station. Different registration, borough and date from the other Aubrey captures.",
    ),
    "asset-d4b7367b3f473536d4b6": (
        "aethonatic-westminster-20260517", "uk-bus-reg:lb69jro",
        "Red First bus BCE47022 with older Enviro400EV body shape and separate upper and lower windshield masks.",
    ),
    "asset-ac53064f11386755f312": (
        "aubrey-east-london-20250104", "uk-stagecoach:86196",
        "Red Stagecoach Volvo BZL double-decker at Upton Park, identified by plate LJ24ZRE. Keep together with the Beckton BD11 from the same photographer and date.",
    ),
    "asset-712421f2730cddbb5568": (
        "ukbusimage-86182-20250716", "uk-stagecoach:86182",
        "Red Stagecoach London Volvo BZL double-decker numbered 86182 in service. Distinct unit and date from the other BZLs.",
    ),
    "asset-edf6374559d19715865a": (
        "ukbusimage-canary-wharf-20250926", "uk-stagecoach:86199",
        "Red Stagecoach London Volvo BZL 86199 on route 277 at Canary Wharf.",
    ),
}


def main():
    inventory = json.loads(CATALOG.read_bytes())
    judgments, provenance = defaultdict(dict), {}
    for identifier, (group, instance, evidence) in SCREENED_CAPTURES.items():
        asset = inventory["assets"][identifier]
        subject = inventory["targets"][asset["category"]]["id"]
        judgments[subject][identifier] = 3
        provenance[identifier] = {"group": group, "captured": asset["declared_capture"],
                                  "physical_instance": instance, "evidence": evidence}
    screened = {"schema": 1, "design_sha256": screening_digest(inventory), "reviewer": "technical-source-screening",
                "judgments": judgments, "provenance": provenance}
    development = json.loads((DEVELOPMENT_ADMIN / "design.json").read_bytes())
    plan = plan_sources(inventory, screened, dict.fromkeys(PROMPTS, "test"), OUTPUT, development)
    require(not plan["shortfall"] and not plan["matched_control_shortfall"], "Insufficient BD11 captures or matched controls")
    earlier = [json.loads(path.read_bytes()) for path in Path("data").glob("prospective_*/design.json") if path.parent != ADMIN]
    groups = {row["group"] for design in earlier for role in MINIMUM for row in design[role]}
    hashes = {row["original_sha256"] for design in earlier for role in MINIMUM for row in design[role]}
    require(not groups & {row["group"] for row in provenance.values()}, "An earlier wave uses a proposed bus group")
    require(not hashes & {inventory["assets"][key]["sha256"] for key in provenance}, "An earlier wave uses a proposed bus image")
    plan["selection"] = {"source": "technical_screening_proposal.json", "excluded_shared_event_assets": {},
                         "scope": "Identifiable individually numbered BD11s and visually close double-deckers. Two photographer-outing groups are reserved to the gallery."}
    ADMIN.mkdir(parents=True, exist_ok=True)
    write_prepared_record(ADMIN / "technical_screening_proposal.json", canonical_json(screened))
    write_prepared_record(ADMIN / "provisional_allocation.json", canonical_json(plan))
    print(json.dumps({key: plan[key] for key in ("allocated_groups_by_identity", "matched_control_groups_by_identity")}, indent=2))


if __name__ == "__main__":
    main()
