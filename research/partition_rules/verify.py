import hashlib
import json
from collections import Counter

import numpy as np

from research.partition_rules.boards import ROOT, TILES, digest, material, render, save_json
from research.partition_rules.evaluate import RULES


def hashes(image, region):
    a, b, c, d = region
    return [hashlib.sha256(image.crop((x + a, y + b, x + c, y + d)).tobytes()).hexdigest() for x, y in TILES]


def main():
    blocks = json.loads((ROOT / "manifest.json").read_text())
    boards = 0
    for block in blocks:
        support = np.array(block["states"])
        if np.unique(RULES[:, support], axis=0).shape[0] != 16:
            raise ValueError("Four demonstrations did not distinguish the rule family")
        for domain in ("objects", "birds"):
            parts = material(block[domain])
            reference = []
            for state in range(8):
                image = render(parts, state)
                inventories = [Counter(hashes(image, region)) for region in
                               ((8, 8, 104, 104), (0, 0, 8, 8), (52, 0, 60, 8))]
                if state == 0:
                    reference = inventories
                assert inventories == reference and [len(c) for c in inventories] == [4, 2, 2]
                boards += 1
    cohorts = [json.loads((ROOT / name).read_text())["photos"] for name in
               ("natural_manifest.json", "assignment_manifest.json")]
    sources = [{p["sha256"] for p in photos} for photos in cohorts]
    board_sources = {sha for b in blocks for record in [*b["support"], b["objects"], b["birds"]]
                     for _, sha in record["sources"]}
    assert not sources[0] & sources[1] and not (sources[0] | sources[1]) & board_sources
    for rows in cohorts:
        assert not {p["species"] for p in rows if p["support"]} & {p["species"] for p in rows if not p["support"]}
        assert len({p["sha256"] for p in rows}) == len(rows)
    receipts = {name: digest(ROOT / name) for name in (
        "results.json", "natural_results.json", "assignment_results.json", "specificity_results.json",
        "encoder_control_results.json", "pooled_diagnostic_results.json", "teaching_results.json")}
    save_json(ROOT / "verification.json", {"balanced_gallery_boards": boards, "unique_board_sources": len(board_sources),
              "unique_natural_sources": list(map(len, sources)), "cross_experiment_exact_source_overlap": 0,
              "all_16_oracle_rules_identifiable_per_teaching_set": True, "result_sha256": receipts})


if __name__ == "__main__":
    main()
