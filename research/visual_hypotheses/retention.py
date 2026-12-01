import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, encode_texts, load_model_and_processor
from research.emerging_concepts.cache import ROOT as PRODUCT
from research.emerging_concepts.retention import average_precision, top
from research.partition_rules.boards import digest, save_json
from research.visual_hypotheses.compile import contextual, load_runs
from research.visual_hypotheses.enroll import ROOT
from research.visual_hypotheses.lineage import CUTOFF
from retrieval import Concept, alias_index, route_query, unit


def timer(features, plain, rules):
    repeated = np.ascontiguousarray(features[np.arange(100000) % len(features)])
    base = []
    experimental = []
    rng = np.random.default_rng(59194)
    for i in range(41):
        begin = {}
        for label in rng.permutation(("legacy", "explanation")):
            now = time.perf_counter()
            score = repeated @ (plain if label == "legacy" else rules[i % len(rules)])
            begin[label] = time.perf_counter() - now
            assert len(score) == len(repeated)
        if i >= 5:
            base.append(begin["legacy"] * 1000)
            experimental.append(begin["explanation"] * 1000)
    return {"base_ms_p50_p95": np.quantile(base, [.5, .95]).tolist(),
            "compiled_ms_p50_p95": np.quantile(experimental, [.5, .95]).tolist(),
            "paired_delta_ms_p50_p95": np.quantile(np.array(experimental) - base, [.5, .95]).tolist()}


def replay(cache, base, models, rows, text, bank):
    features = cache["pooled"][:, 0]
    concepts = models["cases"]
    keys = list(models["assets"])
    indices = {k: i for i, k in enumerate(keys)}
    by_name = {c["concept"]["id"]: c for c in concepts}
    groups = {}
    all_test = set()
    tags = []
    for row in rows:
        concept = by_name[row["concept"]]
        all_test.update(indices[a["id"]] for a in concept["gallery"])
        for r in concept["support"] + concept["gallery"]:
            groups.setdefault(r["group"], set()).add(indices[r["id"]])
        prompt = concept["prompts"]["requested"]
        aliases = (concept["concept"]["name"], f"archive label {len(tags) + 620}")
        enrolled = np.array(row["support"])
        enrolled_groups = {a["group"] for a in concept["support"] if indices[a["id"]] in enrolled} | {row["rival_group"]}
        instance = Concept(aliases[0], aliases, "", features[enrolled], frozenset(keys[i] for i in enrolled),
                           frozenset(enrolled_groups))
        pairs = bank[row["id"]]["taught"]
        vector = np.mean([text[contextual(a)] - text[contextual(b)] for a, b in pairs], axis=0) if pairs else text[prompt]
        correct = [indices[asset["id"]] for asset in concept["gallery"] if row["concept"] in asset["concepts"]]
        tags.append((instance, vector, np.array(correct)))
    vectors = np.stack([r[1] for r in tags])
    target_mask = np.isin(np.arange(len(keys)), list(all_test))
    withheld = [set().union(*(groups[g] for g in obj.support_groups)) for obj, _, _ in tags]
    protected = target_mask & ~np.isin(np.arange(len(keys)), list(set().union(*withheld)))
    active_scores = features @ vectors.T
    bird = unit(base["images"])
    bird_prompts = unit(base["species_text"])
    old = bird @ bird_prompts.T
    rule_scores = bird @ vectors.T
    separated = np.argsort(-old, axis=0, kind="stable")
    preserved_species = int(np.all(separated == np.argsort(-(bird @ bird_prompts.T), axis=0, kind="stable"), axis=0).sum())
    overlay = np.concatenate((old, rule_scores), axis=1)
    unscoped = float((overlay.argmax(axis=1) >= old.shape[1]).mean())
    generator_rules = [i for i, row in enumerate(rows) if bank[row["id"]]["taught"]]
    if generator_rules:
        invented_activation = float((rule_scores[:, generator_rules].max(axis=1) > 0).mean())
    else:
        invented_activation = None
    rng = np.random.default_rng(59194)
    checks = []
    for order in [np.arange(len(tags)), *(rng.permutation(len(tags)) for _ in range(9))]:
        registered = []
        lost = fixed = failures = queries = 0
        prior = {}
        full = target_mask.copy()
        for turn, key in enumerate(order):
            registered.append(tags[key][0])
            index = alias_index(registered)
            full[list(withheld[key])] = False
            for existing in order[:turn + 1]:
                obj, _, targets = tags[existing]
                found, _ = route_query(f"a photo of {obj.aliases[1]}", registered, index)
                ok = len(found) == 1 and found[0] is obj
                failures += int(not ok)
                relevant_score = active_scores[:, existing] if ok else np.zeros(len(keys))
                ranks = top(relevant_score, protected)
                metric = average_precision(top(relevant_score, full), targets)
                if existing in prior:
                    old_order, old_metric = prior[existing]
                    fixed += int(not np.array_equal(old_order, ranks))
                    lost += int(metric < old_metric - 1.e-10)
                    queries += 1
                prior[existing] = (ranks, metric)
        checks.append({"rank_changes_on_protected": fixed, "ap_losses_on_unprotected": lost,
                       "older_query_checks": queries, "alias_failures": failures})
    remaining = target_mask & ~np.isin(np.arange(len(keys)), list(set().union(*withheld)))
    count = sum(int((~remaining[y]).sum()) for _, _, y in tags)
    return {"concepts": len(tags), "successful_generated_registrations": len(generator_rules),
            "old_species_unchanged": preserved_species, "legacy_queries": len(bird_prompts), "legacy_images": len(bird),
            "unscoped_raw_score_competition_on_birds": unscoped,
            "unscoped_positive_explanation_score_on_birds": invented_activation,
            "original_relevance_judgments": sum(len(y) for _, _, y in tags), "removed_relevant": count,
            "rank_replays": checks, "timing": timer(features, bird_prompts[0], vectors), "compiled_bytes_per_concept": int(vectors[0].nbytes)}


def main():
    plan = ROOT / "episodes.json"
    episodes = json.loads(plan.read_bytes())["episodes"]
    manifest = json.loads((PRODUCT / "manifest.json").read_bytes())
    available = load_runs(episodes)["qwen"]
    chosen = {}
    for item in episodes:
        if item["date"] > CUTOFF["qwen"] and item["wave"] != "prospective_development":
            chosen.setdefault(item["concept"], item)
    rows = sorted(chosen.values(), key=lambda r: (r["date"], r["concept"]))
    phrases = sorted({contextual(p) for item in rows for pair in available[item["id"]]["taught"] for p in pair})
    report = {"plan": digest(plan), "source": digest(ROOT / "retention.py"), "models": {}}
    for c in CHECKPOINTS:
        tag = "clip" if c == CLIP else "siglip"
        model, processor, _ = load_model_and_processor(c, local_files_only=True)
        generated = dict(zip(phrases, encode_texts(model, processor, phrases).cpu().numpy()))
        with np.load(PRODUCT / f"{tag}_features.npz", allow_pickle=False) as archive, np.load(Path("audit") / f"features_{tag}.npz", allow_pickle=False) as base:
            text = dict(zip(archive["prompts"], archive["text"]))
            text.update(generated)
            report["models"][tag] = replay(dict(archive), dict(base), manifest, rows, text, available)
        print(tag, {k: v for k, v in report["models"][tag].items() if k != "rank_replays"}, flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    save_json(ROOT / "retention_results.json", report)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
