import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, embedding_space
from research.benchmark_ilias import make_partitions, ranked_metrics
from research.benchmark_ilias_router import bound
from research.cache_ilias import MANIFEST, feature_path
from retrieval import NEGATION, Asset, ConceptStore, alias_index, route_query, tokens


OUTPUT = Path(__file__).resolve().parent / "ilias_alias_stream.json"
STAGES = (10, 100, 1_000)
ORDERS = 10
WEIGHT = .25


def alias(number):
    return f"vexal{number + 1017}"


def alias_prompt(name):
    return f"a photo of the object called {name}"


def load_bank(path, space, data, manifest, canonical):
    store = ConceptStore(path, space)
    times = []
    for i, index in enumerate(canonical):
        item = manifest["support"][index]
        before = time.perf_counter()
        store.register(alias(i), (), "", (Asset(item["sha256"], item["sha256"], item["id"]),), data["support"][index:index+1])
        times.append((time.perf_counter() - before) * 1000)
    loaded = {record.name: record for record in store.load()}
    return [loaded[alias(i)] for i in range(len(canonical))], {
        "bytes": path.stat().st_size,
        "transaction_only_p50_p95_ms_at_first_100": np.quantile(times[:100], [.50, .95]).tolist(),
        "transaction_only_p50_p95_ms_at_last_100": np.quantile(times[-100:], [.50, .95]).tolist(),
    }


def score_outcomes(data, bank, gallery_labels):
    supports = np.stack([concept.support[0] for concept in bank])
    text = data["nonce"]
    relevance = gallery_labels[None, :] == np.arange(len(text))[:, None]
    base = ranked_metrics(text @ data["gallery"].T, relevance)
    enriched = ranked_metrics((text + WEIGHT * supports) @ data["gallery"].T, relevance)
    return base, enriched


def routed(query, concepts, index):
    return tuple(c.name for c in route_query(query, concepts, index)[0])


def replay(order, bank, descriptions, base, enriched):
    first = {}
    peak = {}
    stages = []
    for size in STAGES:
        selected = order[:size]
        enrolled = [bank[i] for i in selected]
        index = alias_index(enrolled)
        exact = []
        contextual = []
        unknown = []
        negated = []
        ordinary = [bool(routed(query, enrolled, index)) for query in descriptions]
        for i in selected:
            name = bank[i].name
            exact.append(routed(alias_prompt(name), enrolled, index) == (name,))
            contextual.append(routed(f"{name}: {descriptions[i]}", enrolled, index) == (name,))
            unknown.append(bool(routed(alias_prompt(name + "s"), enrolled, index)))
            negated.append(bool(routed(f"a photograph of a table without {name}", enrolled, index)))
        pair_checks = [routed(f"a photograph of {a.name} beside {b.name}", enrolled, index) == (a.name, b.name)
                       for a, b in zip(enrolled, enrolled[1:])]
        quality = np.where(np.array(exact)[:, None], enriched[selected], base[selected])
        old = {int(i): float(row[2]) for i, row in zip(selected, quality) if int(i) in first}
        backward = {i: value-first[i] for i, value in old.items()}
        previous_peak = {i: value-peak[i] for i, value in old.items()}
        for i, value in zip(selected, quality[:, 2]):
            first.setdefault(int(i), float(value))
            peak[int(i)] = max(peak.get(int(i), -np.inf), float(value))
        stages.append({"bank_size": size, "exact_routes": sum(exact), "contextual_exact_routes": sum(contextual),
                       "contextual_exact_routes_broad_negation":sum(ok and not NEGATION.intersection(tokens(descriptions[i]))
                                                                    for i, ok in zip(selected, contextual)),
                       "two_entity_trials": len(pair_checks), "two_entity_exact_routes": sum(pair_checks),
                       "unregistered_suffix_routes": sum(unknown), "explicit_negation_routes": sum(negated),
                       "description_queries": len(descriptions), "description_activations": sum(ordinary),
                       "nominal_binomial_95pct_description_activation_upper": bound(sum(ordinary), len(descriptions)),
                       "old_size": len(old), "old_changed": sum(x != 0. for x in backward.values()),
                       "old_mean_backward_ndcg10": float(np.mean(list(backward.values()))) if backward else None,
                       "old_worst_decile_backward_ndcg10": float(np.quantile(list(backward.values()),.1)) if backward else None,
                       "old_mean_final_minus_peak": float(np.mean(list(previous_peak.values()))) if previous_peak else None,
                       "mean_ap_hit1_ndcg10": quality.mean(axis=0).tolist()})
    return stages


def main():
    content = MANIFEST.read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()
    manifest = json.loads(content)
    canonical, _, _, _, _ = make_partitions(manifest)
    if len(canonical) != STAGES[-1]:
        raise ValueError("Use the 1,000-object ILIAS core manifest")
    descriptions = [manifest["text"][key] for key in manifest["concepts"]]
    by_concept = {concept:i for i,concept in enumerate(manifest["concepts"])}
    labels = np.array([by_concept[r["concept"]] for r in manifest["gallery"]])
    orders = [np.random.default_rng(3411 + seed).permutation(len(canonical)) for seed in range(ORDERS)]
    output = {"core_sha256": fingerprint, "bank_sizes": STAGES, "orders": [row.tolist() for row in orders],
              "coverage_scope": "invented exact aliases over real objects and genuine ILIAS descriptions; repeated orders reuse queries",
              "background_scope": "description queries omit invented registration aliases and may refer to enrolled objects; nominal binomial bounds do not estimate real traffic",
              "gallery_size": len(labels), "weight": WEIGHT, "models": {}}
    with tempfile.TemporaryDirectory() as folder:
        for num, name in enumerate(CHECKPOINTS):
            with np.load(feature_path(name, fingerprint), allow_pickle=False) as stored:
                data = dict(stored)
            path = Path(folder) / f"bank-{num}.sqlite3"
            bank, store = load_bank(path, embedding_space(name), data, manifest, canonical)
            base, enriched = score_outcomes(data, bank, labels)
            replays = [replay(order, bank, descriptions, base, enriched) for order in orders]
            output["models"][name] = {"embedding_space": embedding_space(name), "store": store, "orders": replays}
            final = replays[0][-1]
            print(name, final, flush=True)
    OUTPUT.write_text(json.dumps(output, allow_nan=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
