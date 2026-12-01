import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from research.assemble_prospective_study import WAVES
from research.benchmark_prospective import enrollment_batches, enrollment_routes, support_bank
from research.bundle_prospective_review import load_waves
from research.cohort_review import canonical_json, digest, file_sha256
from research.validate_cohort import REVIEW_ROWS, require
from retrieval import ROUTER_VERSION


PROBES = Path(__file__).with_name("prospective_route_probes.json")
IDENTITY_METADATA = Path(__file__).with_name("prospective_route_identity_metadata.json")
BASELINE = Path(__file__).with_name("prospective_route_audit.json")
OUTPUT = Path(__file__).with_name("prospective_route_audit_configured.json")


def grade_routes(rows, snapshots):
    first_registration = {key: i for i, step in enumerate(snapshots) for key in step["added"]}
    results = defaultdict(list)
    for key, row in rows.items():
        expected = set(row["expected"])
        ready = max((first_registration[target] for target in expected), default=0)
        routes = [state["routes"][key] for state in snapshots]
        agrees = [set(route) == expected for route in routes[ready:]]
        results[row["kind"]].append({**row, "ready_step": ready, "route_at_ready": routes[ready], "final_route": routes[-1],
            "final_exact": agrees[-1], "ever_incorrect_from_ready": not all(agrees),
            "lost_correct_route": any(a and not b for a, b in zip(agrees, agrees[1:])),
            "unexpected_before_ready": any(set(route) - expected for route in routes[:ready])})
    return {key: {"count": len(records), "final_exact": sum(row["final_exact"] for row in records),
                  "ever_incorrect_from_ready": sum(row["ever_incorrect_from_ready"] for row in records),
                  "lost_correct_route": sum(row["lost_correct_route"] for row in records),
                  "probes": records} for key, records in results.items()}


def main():
    waves = load_waves(WAVES)
    design = {field: [row for _, _, wave in waves for row in wave[field]] for field in REVIEW_ROWS}
    probe_set = json.loads(PROBES.read_bytes())
    identity_metadata = json.loads(IDENTITY_METADATA.read_bytes())
    require(probe_set["schema"] == 1, "Unsupported routing probe schema")
    require(identity_metadata["schema"] == 1, "Unsupported routing metadata schema")
    rows = {row["id"]: {"text": row["model_text"]["requested"], "expected": row["concepts"], "kind": "registered_" + row["kind"]}
            for row in design["queries"] if row["partition"] == "test"}
    rows.update({f"probe-{i}": row for i, row in enumerate(probe_set["probes"], 1)})
    names = {row["id"] for row in design["concepts"] if row["partition"] == "test"}
    require(all(set(row["expected"]) <= names for row in rows.values()), "A routing probe names a concept outside the replay")
    bank = support_bank(design, {row["id"]: np.zeros(1) for row in design["support"]})
    metadata = identity_metadata["concepts"]
    require(metadata.keys() <= names, "Routing metadata names a concept outside the replay")
    configured = {**bank, **{key: replace(bank[key], aliases=(*bank[key].aliases, *values.get("aliases", ())),
                                          excluded_aliases=tuple(values.get("excluded_aliases", ())))
                             for key, values in metadata.items()}}
    requests = {key: row["text"] for key, row in rows.items()}
    batches = enrollment_batches(design, "test", bank)
    conditions = {name: grade_routes(rows, enrollment_routes(batches, memories, requests))
                  for name, memories in (("scoped_with_frozen_names", bank), ("scoped_with_authored_names", configured))}
    baseline = json.loads(BASELINE.read_bytes())
    wave_hashes = {lock.parent.name: digest(wave) for lock, _, wave in waves}
    probe_hash = digest(probe_set)
    same_inputs = baseline["wave_sha256"] == wave_hashes and baseline["probes_sha256"] == probe_hash
    if same_inputs:
        conditions["original_router"] = baseline["by_kind"]
    output = {"schema": 1, "status": "authored_routing_development_comparison_without_gallery_scoring", "probes_sha256": probe_hash,
              "router_version": ROUTER_VERSION,
              "identity_metadata_sha256": digest(identity_metadata), "original_report_sha256": file_sha256(BASELINE),
              "wave_sha256": wave_hashes, "conditions": conditions, "batches": batches}
    OUTPUT.write_bytes(canonical_json(output))
    for name, graded in conditions.items():
        print(name, {key: (record["final_exact"], record["count"], record["lost_correct_route"]) for key, record in graded.items()})


if __name__ == "__main__":
    main()
