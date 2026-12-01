import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from research.build_product_inbox_board import screening_digest
from research.cohort_review import VALID_ID, canonical_json, digest, file_sha256, safe_media_path
from research.prepare_product_inbox import INVENTORY, OUT
from research.validate_cohort import INSTANCE_FIELDS, MIN_MATCHED_CONTROL_GROUPS, capture_start, require, validate_instance_groups


BALLOT = OUT / "screening-provenance.json"
PARTITIONS = Path("data/prospective_partitions.json")
SOURCE_PLAN = Path("data/prospective_source_plan.json")
FROZEN_DEVELOPMENT = Path("data/prospective_development/design.json")
SUPPORT_GROUPS = 5
GALLERY_GROUPS = 2
MINIMUM = {"support": SUPPORT_GROUPS, "gallery": GALLERY_GROUPS}


def reviewed_assets(inventory, ballot, selected, media_root, matched_controls=None):
    require(ballot.get("schema") == 1 and ballot.get("design_sha256") == screening_digest(inventory),
            "Use a screening ballot exported from the current image pool")
    require(bool(ballot.get("reviewer", "").strip()), "Record the provenance reviewer's ID")
    require(set(selected.values()) <= {"development", "test", "confirmation"} and bool(selected), "Invalid selected partitions")
    targets = {detail["id"]: detail for detail in inventory["targets"].values()}
    require(selected.keys() <= targets.keys(), "The partition plan contains unknown identities")
    control_ids = {control for values in (matched_controls or {}).values() for control in values}
    require(control_ids <= targets.keys() and not control_ids.intersection(selected), "Matched controls must be known distinct subjects")
    approved = []
    for identifier, item in inventory["assets"].items():
        scope = inventory["targets"][item["category"]]
        concept = scope["id"]
        if (concept not in selected and concept not in control_ids) or ballot["judgments"].get(concept, {}).get(identifier) != 3:
            continue
        source = ballot.get("provenance", {}).get(identifier, {})
        group = source.get("group", "").strip().casefold()
        evidence = source.get("evidence", "").strip()
        capture = {key: source[key] for key in ("captured", "capture_window") if key in source}
        require(bool(VALID_ID.fullmatch(group)) and bool(evidence) and bool(capture),
                f"Clear match {identifier} needs a capture date, group and evidence")
        known_group = item.get("known_source_group")
        require(not known_group or group == known_group, f"Use the verified capture group {known_group} for {identifier}")
        require(capture_start(capture) >= date.fromisoformat(scope["date"]), f"Capture predates the target boundary: {identifier}")
        require(file_sha256(safe_media_path(media_root, item["path"])) == item["sha256"], f"Candidate bytes changed: {identifier}")
        role = {"concepts": [concept], "partition": selected[concept]} if concept in selected else {"concepts": [], "control_id": concept}
        instances = {key: source[key] for key in INSTANCE_FIELDS if key in source}
        approved.append({**item, **role, **instances, **capture, "group": group, "capture_evidence": evidence})
    return approved


def allocate_groups(assets, selected, matched_controls=None, reserved_groups=None):
    validate_instance_groups(assets)
    matched_controls = matched_controls or {}
    reserved_groups = reserved_groups or {}
    require(matched_controls.keys() <= selected.keys(), "Controls refer to an unselected identity")
    match_targets = defaultdict(set)
    for concept, controls in matched_controls.items():
        for control in controls:
            match_targets[control].add(concept)
    assets_by_group = defaultdict(dict)
    controls_by_group = defaultdict(dict)
    for item in sorted(assets, key=lambda row: (not row.get("support_eligible", True), row["sha256"])):
        if not item["concepts"]:
            control = item["control_id"]
            require(control in match_targets, f"Unexpected control subject: {control}")
            controls_by_group[item["group"]].setdefault(control, item)
            continue
        concept, = item["concepts"]
        require(item["partition"] == selected[concept], f"Mismatched partition for {item['id']}")
        assets_by_group[item["group"]].setdefault(concept, item)
    memberships = {(group, selected[concept], role) for group, items in assets_by_group.items()
                   for concept, item in items.items() for role in MINIMUM if role=="gallery" or item.get("support_eligible", True)}
    memberships.update((group, selected[concept], "gallery") for group, items in controls_by_group.items()
                       for control in items for concept in match_targets[control])
    memberships = sorted((group, partition, role) for group, partition, role in memberships
                         if reserved_groups.get(group, (partition, role)) == (partition, role))
    deficits = [(concept, role) for concept in sorted(selected) for role in MINIMUM]
    deficits += [(concept, "matched_control") for concept in sorted(matched_controls)]
    total_width = len(memberships) + len(deficits)
    column = {membership: i for i, membership in enumerate(memberships)}
    weights = np.ones(total_width, dtype=float)
    upper_bounds = np.ones(total_width, dtype=float)
    rows, columns, lower, upper = [], [], [], []

    def constraint(indices, minimum, maximum):
        rows.extend([len(lower)] * len(indices))
        columns.extend(indices)
        lower.append(minimum)
        upper.append(maximum)

    occupied = defaultdict(list)
    eligible = defaultdict(list)
    normalizer = 1 + 2 * len(memberships) * len(selected)
    for membership in memberships:
        i = column[membership]
        group, partition, role = membership
        occupied[group].append(i)
        labels = [concept for concept, item in assets_by_group[group].items()
                  if selected[concept] == partition and (role=="gallery" or item.get("support_eligible", True))]
        controls = set()
        if role == "gallery":
            controls = {concept for control in controls_by_group[group] for concept in match_targets[control]
                        if selected[concept] == partition}
        weights[i] = -(len(labels) + len(controls)) / normalizer if role == "gallery" else 0.
        for label in labels:
            eligible[label, role].append(i)
        for concept in controls:
            eligible[concept, "matched_control"].append(i)
    for indices in occupied.values():
        constraint(indices, 0., 1.)
    for index, (concept, role) in enumerate(deficits, start=len(memberships)):
        limit = MIN_MATCHED_CONTROL_GROUPS if role == "matched_control" else MINIMUM[role]
        upper_bounds[index] = limit
        constraint([*eligible[concept, role], index], limit, limit if role == "support" else np.inf)
    matrix = coo_array((np.ones(len(rows)), (np.array(rows, dtype=np.int32), np.array(columns, dtype=np.int32))),
                       shape=(len(lower), total_width)).tocsc()
    result = milp(weights, integrality=np.ones(total_width), bounds=Bounds(np.zeros(total_width), upper_bounds),
                  constraints=LinearConstraint(matrix, lower, upper))
    require(result.success, f"Source assignment could not be evaluated: {result.message}")
    assigned = {role: [] for role in MINIMUM}
    for i, (group, partition, role) in enumerate(memberships):
        if result.x[i] > .5:
            assigned[role].extend(item for item in assets_by_group[group].values()
                                  if item["partition"] == partition and (role=="gallery" or item.get("support_eligible", True)))
            if role == "gallery":
                assigned[role].extend({**item, "partition": partition} for control, item in controls_by_group[group].items()
                                      if any(selected[concept] == partition for concept in match_targets[control]))
    quota = {concept: {role: sum(concept in row["concepts"] for row in assigned[role]) for role in MINIMUM} for concept in sorted(selected)}
    missing = {concept: {role: max(0, need - quota[concept][role]) for role, need in MINIMUM.items()}
               for concept in quota if any(quota[concept][role] < need for role, need in MINIMUM.items())}
    universe = {concept: len(eligible[concept, "support"]) for concept in sorted(selected)}
    controls_allocated = {concept: len({row["group"] for row in assigned["gallery"] if row["partition"] == selected[concept]
                                       and row.get("control_id") in controls}) for concept, controls in sorted(matched_controls.items())}
    control_shortfall = {concept: MIN_MATCHED_CONTROL_GROUPS - count for concept, count in controls_allocated.items()
                         if count < MIN_MATCHED_CONTROL_GROUPS}
    report = {"eligible_groups_by_identity": universe, "allocated_groups_by_identity": quota, "shortfall": missing, **assigned}
    if matched_controls:
        report.update(matched_control_groups_by_identity=controls_allocated, matched_control_shortfall=control_shortfall)
    return report


def plan_sources(inventory, ballot, selected, media_root, development=None):
    definitions = {entry["id"]: entry for entry in inventory["targets"].values()}
    require(selected.keys() <= definitions.keys(), "The partition plan contains unknown identities")
    matches = {key: definitions[key]["matched_control_ids"] for key in selected if definitions[key].get("matched_control_ids")}
    assets = reviewed_assets(inventory, ballot, selected, media_root, matches)
    reserved = {} if development is None else {row["group"]: ("development", role)
                                                for role in MINIMUM for row in development[role]}
    excluded_development_duplicates = 0
    if development is not None:
        require(not set(selected).intersection(row["id"] for row in development["concepts"]),
                "The frozen development identities already have a source allocation")
        prior_hashes = {row.get("original_sha256", row["sha256"]) for role in MINIMUM for row in development[role]}
        eligible = [row for row in assets if row["sha256"] not in prior_hashes]
        excluded_development_duplicates = len(assets) - len(eligible)
        assets = eligible
        validate_instance_groups([*(row for role in MINIMUM for row in development[role]), *assets])
    plan = allocate_groups(assets, selected, matches, reserved)
    return {"screening_sha256": screening_digest(inventory), "provenance_ballot_sha256": digest(ballot),
            "partition_plan_sha256": digest(selected), "protected_development_sha256": digest(development) if development else None,
            "assets_approved": len(assets), "excluded_development_duplicates": excluded_development_duplicates, **plan}


def main():
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    ballot = json.loads(BALLOT.read_text(encoding="utf-8"))
    selected = json.loads(PARTITIONS.read_text(encoding="utf-8"))
    development = json.loads(FROZEN_DEVELOPMENT.read_bytes()) if FROZEN_DEVELOPMENT.is_file() else None
    record = plan_sources(inventory, ballot, selected, OUT, development)
    diagnostic = {key: value for key, value in record.items() if key not in MINIMUM}
    print(json.dumps(diagnostic, indent=2))
    require(not record["shortfall"] and not record.get("matched_control_shortfall"),
            "The reviewed capture groups do not support the requested partitions and roles")
    content = canonical_json(record)
    require(not SOURCE_PLAN.exists() or SOURCE_PLAN.read_bytes() == content, "A different source plan already exists")
    SOURCE_PLAN.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_PLAN.write_bytes(content)
    print(f"{len(record['support'])} support assets, {len(record['gallery'])} gallery assets")


if __name__ == "__main__":
    main()
