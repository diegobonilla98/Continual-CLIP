import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, embedding_space
from research.benchmark_ilias import make_partitions, ranked_metrics
from research.benchmark_ilias_router import bound, calibration
from research.benchmark_ilias_scale import cached_common_prefix
from research.cache_ilias import MANIFEST, feature_path
from research.cache_ilias_distractors import feature_chunk_path, load_state


OUTPUT = Path(__file__).resolve().parent / "ilias_open_set.json"
STAGES = (10, 100, 1000)
ORDERS = 10
FIT_SHARD = 0
THRESHOLD_SHARD = 13
TEST_SHARDS = (29, 43)
NOMINAL_FPR = .005
WEIGHT = .25
METHODS = ("peak", "margin", "standardized_peak", "standardized_margin")


def confidence(affinity, method):
    scores, winners = affinity.topk(2, dim=1)
    return winners[:, 0].cpu().numpy(), (scores[:, 0]-scores[:, 1] if method.endswith("margin") else scores[:, 0]).cpu().numpy()


def distractor_embeddings(records, name, device):
    parts = [np.load(feature_chunk_path(name, record), allow_pickle=False) for record in records]
    return torch.from_numpy(np.concatenate(parts)).to(device)


def summarize_quality(acceptance, identities, known, base_scores, memory_scores, relevance, baseline, first):
    scores = base_scores[known] + WEIGHT * memory_scores[identities[known]] * acceptance[known, None]
    valid = relevance[known].any(axis=1)
    ndcg = np.full(len(known), np.nan)
    ndcg[valid] = ranked_metrics(scores[valid], relevance[known][valid])[:, 2]
    unchanged = ndcg[:STAGES[0]]
    first = unchanged.copy() if first is None else first
    difference = unchanged-first
    return first, {"known_search_queries": int(valid.sum()), "known_baseline_ndcg10":float(np.nanmean(baseline[known])),
                   "known_routed_ndcg10":float(np.nanmean(ndcg)), "old_evaluable_queries":int(np.isfinite(difference).sum()),
                   "old_cohort_mean_backward_ndcg10":float(np.nanmean(difference)),
                   "old_cohort_worst_decile_backward_ndcg10":float(np.nanquantile(difference,.1))}


def replay(data, canonical, available, query_rows, stage_rows, background_images, threshold_images, test_images, device):
    support = data["support"][canonical]
    prototypes = torch.from_numpy(support).to(device)
    query = data["gallery"][query_rows]
    base = query @ data["gallery"].T
    base[np.arange(len(query_rows)), query_rows] = -np.inf
    relevance = np.zeros_like(base, dtype=bool)
    for i, indexes in enumerate(available):
        relevance[i, indexes] = True
    relevance[np.arange(len(query_rows)), query_rows] = False
    valid = relevance.any(axis=1)
    base_metrics = np.full(len(query_rows), np.nan)
    base_metrics[valid] = ranked_metrics(base[valid], relevance[valid])[:, 2]
    memory = support @ data["gallery"].T

    background_affinity = background_images @ prototypes.T
    threshold_affinity = threshold_images @ prototypes.T
    test_affinity = test_images @ prototypes.T
    known_affinity = torch.from_numpy(query).to(device) @ prototypes.T
    location = background_affinity.mean(dim=0)
    scale = background_affinity.std(dim=0).clamp_min(1.e-6)
    orders = []
    for ordinal, order in enumerate(stage_rows):
        records = []
        frozen = {}
        first = {}
        for count in STAGES:
            active = order[:count]
            indices = torch.from_numpy(active).to(device)
            threshold_scores = threshold_affinity.index_select(1, indices)
            test_scores = test_affinity.index_select(1, indices)
            known_scores = known_affinity.index_select(1, indices)
            offset, spread = location[indices], scale[indices]
            for method in METHODS:
                if method.startswith("standardized"):
                    transformed = [(scores-offset)/spread for scores in (threshold_scores, test_scores, known_scores)]
                else:
                    transformed = (threshold_scores, test_scores, known_scores)
                _, calibration_confidence = confidence(transformed[0], method)
                _, test_confidence = confidence(transformed[1], method)
                winners, known_confidence = confidence(transformed[2], method)
                predicted = active[winners]
                cutoff = calibration(calibration_confidence, NOMINAL_FPR)
                frozen.setdefault(method, cutoff)
                for policy, threshold in (("size_calibrated",cutoff), ("frozen_at_10",frozen[method])):
                    accepted = known_confidence > threshold
                    events = int((test_confidence>threshold).sum())
                    unknown_count = len(test_confidence)
                    point = (method, policy)
                    first[point], quality = summarize_quality(accepted, predicted, active, base, memory, relevance, base_metrics, first.get(point))
                    records.append({"bank_size":count,"method":method,"policy":policy,"threshold":threshold,
                                    "unknown_queries":unknown_count,"false_activations":events,"unknown_false_activation_rate":events/unknown_count,
                                    "one_sided_95pct_upper":bound(events,unknown_count),"known_coverage":float(accepted[active].mean()),
                                    "known_correct_activation":float((accepted[active] & (predicted[active]==active)).mean()),**quality})
        orders.append(records)
        print("completed enrollment order", ordinal+1, flush=True)
    return orders, {"null_fit_images":len(background_images),"threshold_images":len(threshold_images),"unseen_unknown_images":len(test_images),
                    "known_queries_with_another_relevant_image":int(valid.sum())}


def main():
    content = MANIFEST.read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()
    manifest = json.loads(content)
    state = load_state(fingerprint)
    chunks = cached_common_prefix(state)
    fit = [record for record in chunks if record["shard"] == FIT_SHARD]
    calibration = [record for record in chunks if record["shard"] == THRESHOLD_SHARD]
    test = [record for record in chunks if record["shard"] in TEST_SHARDS]
    if not fit or not calibration or not test:
        raise ValueError("Encode the null-fit, threshold and test shards before measuring open-set routing")
    canonical, available, _, _, _ = make_partitions(manifest)
    rng = np.random.default_rng(9316)
    query_rows = np.array([rng.choice(row) for row in available])
    orders = [np.random.default_rng(451+index).permutation(len(canonical)) for index in range(ORDERS)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("highest")
    report = {"core_sha256":fingerprint,"bank_sizes":STAGES,"orders":ORDERS,"nominal_false_activation":NOMINAL_FPR,
              "negative_source_scope":"sampled historical mini-ILIAS YFCC shards; image hashes are disjoint; capture sessions and creators are unavailable",
              "known_query_ids":[manifest["gallery"][i]["id"] for i in query_rows],
              "null_fit_shard":FIT_SHARD,"threshold_shard":THRESHOLD_SHARD,"test_shards":TEST_SHARDS,
              "source_chunk_sha256":[record["sample_sha256"] for record in chunks], "models":{}}
    for name in CHECKPOINTS:
        with np.load(feature_path(name, fingerprint), allow_pickle=False) as stored:
            data = dict(stored)
        records, coverage = replay(data, canonical, available, query_rows, orders, distractor_embeddings(fit,name,device),
                                   distractor_embeddings(calibration,name,device), distractor_embeddings(test,name,device), device)
        report["models"][name] = {"space":embedding_space(name),"sample_sizes":coverage,"orders":records}
        print(name,[(r["method"],round(r["known_correct_activation"],3),round(r["unknown_false_activation_rate"],4))
                    for r in records[0] if r["policy"]=="size_calibrated" and r["bank_size"]==1000],flush=True)
    OUTPUT.write_text(json.dumps(report,allow_nan=False,separators=(",", ":")),encoding="utf-8")


if __name__=="__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
