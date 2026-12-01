import gc
import json
from collections import defaultdict

import numpy as np
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, encode_texts, load_model_and_processor
from research.emerging_concepts.cache import PROMPTS, ROOT as PRODUCT
from research.emerging_concepts.score import groups, outcomes
from research.partition_rules.boards import digest, save_json
from research.visual_hypotheses.compile import contextual, load_runs, summary
from research.visual_hypotheses.enroll import ROOT
from research.visual_hypotheses.lineage import CUTOFF
from retrieval import unit


def binary_entropy(p):
    p = np.clip(p, 1.e-7, 1 - 1.e-7)
    return -p * np.log(p) - (1 - p) * np.log(1 - p)


def build_task(item, c, lookup, inverse):
    heldout = [inverse[i] for i in item["gallery"]]
    key = item["concept"]
    allowed = set(c["concept"]["matched_control_ids"])
    assets = {r["id"]: r for r in c["gallery"] + c["support"]}
    candidates = [i for i in heldout if key not in assets[i]["concepts"] and assets[i]["control_id"] in allowed]
    for candidate in sorted(candidates):
        rival = assets[candidate]
        remain = [k for k in heldout if assets[k]["group"] != rival["group"] and assets[k]["original_sha256"] != rival["original_sha256"]]
        final = np.array([key in assets[k]["concepts"] for k in remain], dtype=bool)
        if final.any() and (~final).any():
            used = set(item["support"][:3])
            positions = [lookup[r["id"]] for r in c["support"] if lookup[r["id"]] not in used]
            return positions + [lookup[candidate]], np.array([lookup[k] for k in remain]), final
    return None


def decide(features, axes, item, pool, gallery, y, rng):
    if not len(axes):
        return {key: {"pair": .5} for key in ("active", "random_label", "extra_positive", "extra_sibling", "no_label")}, None
    targets = features[item["support"][:3]] @ axes.T
    sibling = features[item["rival"]] @ axes.T
    threshold = (np.median(targets, axis=0) + sibling) / 2.
    raw = (features @ axes.T - threshold) / .04
    probabilities = expit(raw)
    likelihood = np.prod(probabilities[item["support"][:3]], axis=0) * (1 - probabilities[item["rival"]])
    prior = (likelihood + 1.e-12) / (likelihood.sum() + len(axes) * 1.e-12)
    distribution = probabilities[pool]
    vote = distribution @ prior
    information = binary_entropy(vote) - binary_entropy(distribution) @ prior
    tie = np.flatnonzero(np.abs(information - information.max()) < 1.e-10)
    teacher_choice = int(rng.choice(tie))
    after = []
    same = np.zeros((int(y.sum()), int((~y).sum())), dtype=bool)
    labels = [True] * (len(pool) - 1) + [False]
    for t, is_positive in enumerate(labels):
        evidence = distribution[t] if is_positive else 1 - distribution[t]
        posterior = (prior * evidence) / (prior @ evidence)
        after.append(outcomes(probabilities[gallery] @ posterior, y, same)[0])
    old = outcomes(probabilities[gallery] @ prior, y, same)[0]
    report = {"active": after[teacher_choice], "random_label": float(np.mean(after)),
              "extra_positive": float(np.mean(after[:-1])), "extra_sibling": after[-1], "no_label": old}
    return {k: {"pair": v} for k, v in report.items()}, {
        "index": teacher_choice, "positive": labels[teacher_choice], "entropies": information.tolist(),
        "all_scores": after}


def metrics(rows, cluster):
    report = summary(rows, cluster, metrics=("pair",))
    blocks = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (cluster[row["wave"]], row["concept"])
        for control in ("random_label", "extra_positive", "extra_sibling", "no_label"):
            blocks[control][key].append(row["scores"]["active"]["pair"] - row["scores"][control]["pair"])
    paired = {}
    rng = np.random.default_rng(59192)
    for comparator, data in blocks.items():
        sites = defaultdict(list)
        for (block, _), v in data.items():
            sites[block].append(np.mean(v))
        arr = np.array([[sum(v), len(v)] for v in sites.values()])
        trial = arr[rng.integers(len(arr), size=(10000, len(arr)))].sum(axis=1)
        paired[comparator] = [float(arr[:, 0].sum() / arr[:, 1].sum()),
                              *np.quantile(trial[:, 0] / trial[:, 1], [.025, .975]).tolist()]
    return {"main": report, "paired_active": paired, "rows": rows}


def main():
    plan = ROOT / "episodes.json"
    episodes = json.loads(plan.read_bytes())["episodes"]
    runs = load_runs(episodes)["qwen"]
    manifest = json.loads((PRODUCT / "manifest.json").read_bytes())
    concepts = {c["concept"]["id"]: c for c in manifest["cases"]}
    asset_ids = list(manifest["assets"])
    lookup = {name: i for i, name in enumerate(asset_ids)}
    by_wave = groups(manifest["cases"])
    tasks = [e for e in episodes if e["date"] > CUTOFF["qwen"] and e["wave"] != "prospective_development"]
    prepared = [(item, build_task(item, concepts[item["concept"]], lookup, asset_ids)) for item in tasks]
    prepared = [(item, data) for item, data in prepared if data is not None]
    prompts = sorted({contextual(p) for item, _ in prepared for pair in runs[item["id"]]["taught"] for p in pair})
    result = {"source": digest(ROOT / "active_label.py"), "plan": digest(plan), "models": {}}
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        generated = dict(zip(prompts, encode_texts(model, processor, prompts).cpu().numpy()))
        with np.load(PRODUCT / f"{tag}_features.npz", allow_pickle=False) as archive:
            features = archive["pooled"][:, 0]
            lexicon = dict(zip(archive["prompts"], archive["text"]))
        vocabulary = np.stack([lexicon[p] for p in PROMPTS])
        bases = unit(vocabulary[::2] - vocabulary[1::2])
        rng = np.random.default_rng(59192)
        for task_kind in ("generated", "fixed"):
            rows = []
            for item, (pool, gallery, y) in prepared:
                options = runs[item["id"]]["taught"]
                if task_kind == "generated":
                    different = [generated[contextual(a)] - generated[contextual(b)] for a, b in options]
                    axes = unit(np.stack(different)) if different else np.empty((0, features.shape[1]))
                else:
                    initial = np.median((features[item["support"][:3]] - features[item["rival"]]) @ bases.T, axis=0)
                    best = np.argsort(-np.abs(initial), kind="stable")[:16]
                    axes = bases[best] * np.sign(initial[best])[:, None]
                score, choice = decide(features, axes, item, pool, gallery, y, rng)
                rows.append(dict(item, scores=score, queried=choice, pool=pool, protected=gallery.tolist()))
            result["models"].setdefault(tag, {})[task_kind] = metrics(rows, by_wave)
            print(tag, task_kind, result["models"][tag][task_kind]["paired_active"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    save_json(ROOT / "active_results.json", result)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
