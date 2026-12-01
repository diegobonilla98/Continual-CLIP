import json
from itertools import combinations
from math import fsum
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, encode_images, encode_texts, load_model_and_processor
from research.benchmark_named_product import CATALOG, DESIGNS
from research.benchmark_named_product_background_swap import MASKS, REGIONS, SHOTS, prepare
from research.benchmark_named_product_composition import average_precision
from research.benchmark_prospective import GRID, SELECTION_AUDIT_POOLS, audit_development_selection, identity_capture_blocks
from research.cohort_review import canonical_json, digest
from research.validate_cohort import require
from retrieval import score_catalog


OUTPUT = Path(__file__).with_name("named_product_selection_results.json")
VIEWS = ("full", "neutral")
PROMPTS = {"requested": "real_name", "coarse": "coarse", "detailed": "detailed"}
AUDITED_POLICIES = tuple(policy for policy in GRID if any(policy in pool for pool in SELECTION_AUDIT_POOLS.values()))


def policy_scores(pool, vectors, language):
    values = {policy: [] for policy in AUDITED_POLICIES}
    positives, controls = sorted(pool["positive"]), sorted(pool["control"])
    for withheld in combinations(positives, 2):
        ids = sorted([*withheld, *controls])
        gallery = np.stack([vectors[identifier] for identifier in ids])
        grades = np.array([identifier in withheld for identifier in ids])
        eligible = [identifier for identifier in positives if identifier not in withheld]
        references = [(np.stack([vectors[identifier] for identifier in subset]),)
                      for subset in combinations(eligible, SHOTS)]
        for policy in values:
            text, method, weight, beta = policy
            ap = (average_precision(score_catalog(gallery, language[text], support, method, weight, beta), grades)
                  for support in references)
            values[policy].append(fsum(ap) / len(references))
    return {policy: fsum(ap) / len(ap) for policy, ap in values.items()}


def encode_case(model, processor, design, pool, images):
    language = dict(zip(PROMPTS, encode_texts(model, processor, [design["prompts"][name] for name in PROMPTS.values()]).cpu().numpy()))
    return {view: policy_scores(pool, dict(zip(images, encode_images(model, processor, [record[view] for record in images.values()]).cpu().numpy())),
                                language) for view in VIEWS}


def transfer_audit(folds, scores):
    return {
        name: {key: scores[fold["selected"][name]][key] for fold in folds for key in fold["withheld_identities"]}
        for name in SELECTION_AUDIT_POOLS
    }


def main():
    inventory, regions, masks = (json.loads(path.read_bytes()) for path in (CATALOG, REGIONS, MASKS))
    require(masks["region_sha256"] == digest(regions), "Development image regions changed")
    tasks = [prepare(path, inventory, regions, masks) for path, _ in DESIGNS]
    blocks = identity_capture_blocks({design["target"]: {photo["group"] for photo in design["photos"]} for design, _, _ in tasks})
    output = {"schema": 1, "status": "exploratory_development_only", "masks_sha256": digest(masks), "shots": SHOTS,
              "designs": {design["target"]: digest(design) for design, _, _ in tasks}, "models": {}}
    for name in CHECKPOINTS:
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        scores = {view: {policy: {} for policy in AUDITED_POLICIES} for view in VIEWS}
        for design, pool, images in tasks:
            for view, values in encode_case(model, processor, design, pool, images).items():
                for policy, ap in values.items():
                    scores[view][policy][design["target"]] = ap
        audit = audit_development_selection(scores["full"], blocks)
        transfer = transfer_audit(audit["folds"], scores["neutral"])
        output["models"][name] = {
            "embedding_space": model.retrieval_space, "original_photo_selection": audit,
            "neutral_photo_ap_after_original_photo_selection": transfer,
            "scores": {view: [{"policy": policy, "ap_by_identity": record} for policy, record in values.items()]
                       for view, values in scores.items()},
        }
        for selector, report in audit["selectors"].items():
            neutral = list(transfer[selector].values())
            print(name, selector, report["distinct_choices"], report["fitted_macro_ap"], report["withheld_macro_ap"],
                  fsum(neutral) / len(neutral) if neutral else None, flush=True)
        del model
    OUTPUT.write_bytes(canonical_json(output))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
