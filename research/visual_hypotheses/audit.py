import json
from pathlib import Path

import numpy as np

from research.emerging_concepts.cache import ROOT as PRODUCT
from research.partition_rules.boards import digest, save_json
from research.visual_hypotheses.compile import load_runs
from research.visual_hypotheses.enroll import ROOT
from research.visual_hypotheses.lineage import CUTOFF


FILES = ("compiled_results.json", "compiled_with_substitutions.json", "verifier_results.json", "active_results.json",
         "controller_results.json", "foveation_results.json", "retention_results.json")


def main():
    plan = ROOT / "episodes.json"
    model_data = json.loads(plan.read_bytes())
    source = PRODUCT / "manifest.json"
    manifest = json.loads(source.read_bytes())
    if digest(source) != model_data["media"]:
        raise ValueError("Source manifest changed")
    keys = list(manifest["assets"])
    by_concept = {c["concept"]["id"]: c for c in manifest["cases"]}
    episodes = model_data["episodes"]
    for item in episodes:
        c = by_concept[item["concept"]]
        available = {r["id"]: r for r in c["support"] + c["gallery"]}
        a = [available[keys[i]] for i in [*item["support"], item["rival"]]]
        b = [available[keys[i]] for i in item["gallery"]]
        for field in ("id", "group", "original_sha256"):
            if {r[field] for r in a} & {r[field] for r in b}:
                raise ValueError(f"{field} leakage in {item['id']}")
        if item["support"][3] in item["shown"]:
            raise ValueError("Verification image leaked into proposal")
    runs = load_runs(episodes)
    stats = {}
    for tag, bank in runs.items():
        if len(bank) != len(episodes):
            raise ValueError(f"Incomplete run for {tag}")
        fold = [i for i in episodes if i["date"] > CUTOFF[tag.split("_")[0]] and i["wave"] != "prospective_development"]
        rows = [bank[i["id"]] for i in fold]
        both = sum(bool(r["taught"]) and bool(r["permuted"]) for r in rows)
        same = sum(set(r["taught"]) == set(r["permuted"]) and bool(r["taught"]) for r in rows)
        stats[tag] = {"primary_episodes": len(rows), "valid_correct": sum(bool(r["taught"]) for r in rows),
                      "valid_permuted": sum(bool(r["permuted"]) for r in rows), "valid_both": both, "identical_nonempty": same,
                      "correct_generation_seconds_p50_p95": np.quantile([r["time"][0] for r in rows], [.5, .95]).tolist()}
    case = json.loads((ROOT / "controller_manifest.json").read_bytes())
    for r in case["source"].values():
        if digest(Path(r["path"])) != r["sha256"]:
            raise ValueError("Controller photo bytes changed")
    receipts = {name: digest(ROOT / name) for name in FILES}
    print(stats, flush=True)
    save_json(ROOT / "audit_results.json", {"tested_episodes": len(episodes), "overlap_verified": True,
              "report_sha256": receipts, "generation_modes": stats})


if __name__ == "__main__":
    main()
